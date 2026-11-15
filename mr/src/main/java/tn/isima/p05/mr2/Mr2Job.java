package tn.isima.p05.mr2;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.FSDataOutputStream;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;
import org.apache.hadoop.util.VersionInfo;

/**
 * MR2 - TF-IDF distribue : (terme, (parent_asin, tf_raw)) -> df(terme), puis tfidf par produit.
 * Entree : sortie de MR1 (parent_asin TAB terme TAB tf_raw).
 * Sortie : parent_asin TAB terme TAB tf_raw TAB df TAB N TAB tfidf.
 *
 * Usage : hadoop jar p05-mr-1.0.0.jar tn.isima.p05.mr2.Mr2Job -D p05.mr2.n_products=N
 *         [-D p05.mr2.source_run=run_mr1] &lt;entree&gt; &lt;sortie&gt; [run_id]
 * N = nombre de produits reellement representes dans le corpus nettoye (champ N_products du
 * manifest.json du silver) ; il est obligatoire et archive dans _RUN_INFO.json.
 */
public class Mr2Job {

    public static final String N_PRODUCTS = "p05.mr2.n_products";
    public static final String MAX_MALFORMED = "p05.mr2.max_malformed";
    public static final String SOURCE_RUN = "p05.mr2.source_run";

    public enum C {
        LINES_READ, MALFORMED_LINES, MAP_PAIRS_EMITTED, TERMS_SEEN, DF_OUT_OF_RANGE,
        DUPLICATE_PAIRS, BAD_VALUES, ROWS_WRITTEN
    }

    public static class TermMapper extends Mapper<LongWritable, Text, Text, Text> {
        private final Text outKey = new Text();
        private final Text outValue = new Text();

        @Override
        protected void map(LongWritable offset, Text value, Context ctx) throws IOException, InterruptedException {
            ctx.getCounter(C.LINES_READ).increment(1);
            Mr2Logic.Row r = Mr2Logic.parse(value.toString());
            if (r == null) {
                ctx.getCounter(C.MALFORMED_LINES).increment(1);
                return;
            }
            outKey.set(r.term);
            outValue.set(r.parentAsin + "\t" + r.tf);
            ctx.write(outKey, outValue);
            ctx.getCounter(C.MAP_PAIRS_EMITTED).increment(1);
        }
    }

    /**
     * Pas de Combiner : le reducer a besoin de TOUTES les paires (produit, tf) d'un terme pour
     * connaitre df avant de calculer les poids ; un Combiner ne reduirait pas les donnees.
     */
    public static class TfidfReducer extends Reducer<Text, Text, Text, Text> {
        private final Text outKey = new Text();
        private final Text outValue = new Text();
        private long n;

        @Override
        protected void setup(Context ctx) {
            n = ctx.getConfiguration().getLong(N_PRODUCTS, 0L);
        }

        @Override
        protected void reduce(Text term, Iterable<Text> values, Context ctx)
                throws IOException, InterruptedException {
            List<String> products = new ArrayList<String>();
            List<Long> tfs = new ArrayList<Long>();
            Set<String> distinct = new HashSet<String>();
            for (Text v : values) {
                String s = v.toString();
                int tab = s.indexOf('\t');
                String product = s.substring(0, tab);
                products.add(product);
                tfs.add(Long.valueOf(s.substring(tab + 1)));
                if (!distinct.add(product)) {
                    ctx.getCounter(C.DUPLICATE_PAIRS).increment(1);
                }
            }
            ctx.getCounter(C.TERMS_SEEN).increment(1);
            long df = distinct.size();
            if (!Mr2Logic.dfInRange(df, n)) {
                ctx.getCounter(C.DF_OUT_OF_RANGE).increment(1);
                return;
            }
            String termStr = term.toString();
            for (int i = 0; i < products.size(); i++) {
                long tf = tfs.get(i).longValue();
                double w = Mr2Logic.tfidf(tf, df, n);
                if (!Mr2Logic.isFinite(w) || w < 0.0) {
                    ctx.getCounter(C.BAD_VALUES).increment(1);
                    continue;
                }
                outKey.set(products.get(i));
                outValue.set(termStr + "\t" + tf + "\t" + df + "\t" + n + "\t" + Mr2Logic.format(w));
                ctx.write(outKey, outValue);
                ctx.getCounter(C.ROWS_WRITTEN).increment(1);
            }
        }
    }

    public static class Driver extends Configured implements Tool {
        @Override
        public int run(String[] args) throws Exception {
            if (args.length < 2 || args.length > 3) {
                System.err.println("Usage: Mr2Job -D p05.mr2.n_products=N <entree MR1> <sortie> [run_id]");
                return 2;
            }
            Configuration conf = getConf();
            long n = conf.getLong(N_PRODUCTS, 0L);
            if (n <= 0L) {
                System.err.println("Parametre obligatoire manquant ou invalide : -D " + N_PRODUCTS + "=<N> (voir N_products du manifest.json)");
                return 2;
            }
            Path in = new Path(args[0]);
            Path out = new Path(args[1]);
            String runId = args.length == 3 ? args[2] : "mr2-" + System.currentTimeMillis();
            long maxMalformed = conf.getLong(MAX_MALFORMED, 0L);
            String sourceRun = conf.get(SOURCE_RUN, "");
            String started = Instant.now().toString();

            Job job = Job.getInstance(conf, "p05-mr2-" + runId);
            job.setJarByClass(Mr2Job.class);
            job.setMapperClass(TermMapper.class);
            job.setReducerClass(TfidfReducer.class);
            job.setMapOutputKeyClass(Text.class);
            job.setMapOutputValueClass(Text.class);
            job.setOutputKeyClass(Text.class);
            job.setOutputValueClass(Text.class);
            FileInputFormat.addInputPath(job, in);
            FileOutputFormat.setOutputPath(job, out); // echoue si la sortie existe deja

            if (!job.waitForCompletion(true)) {
                return 1;
            }

            long lines = value(job, C.LINES_READ);
            long malformed = value(job, C.MALFORMED_LINES);
            long emitted = value(job, C.MAP_PAIRS_EMITTED);
            long terms = value(job, C.TERMS_SEEN);
            long dfBad = value(job, C.DF_OUT_OF_RANGE);
            long dup = value(job, C.DUPLICATE_PAIRS);
            long bad = value(job, C.BAD_VALUES);
            long written = value(job, C.ROWS_WRITTEN);

            boolean invariant = emitted == written;
            boolean valid = invariant && malformed <= maxMalformed && dfBad == 0L && dup == 0L && bad == 0L;

            StringBuilder sb = new StringBuilder();
            sb.append("{\n");
            sb.append("  \"job\": \"MR2\",\n");
            sb.append("  \"run_id\": \"").append(esc(runId)).append("\",\n");
            sb.append("  \"status\": \"").append(valid ? "VALID" : "INVALID").append("\",\n");
            sb.append("  \"input\": \"").append(esc(in.toString())).append("\",\n");
            sb.append("  \"source_mr1_run\": \"").append(esc(sourceRun)).append("\",\n");
            sb.append("  \"output\": \"").append(esc(out.toString())).append("\",\n");
            sb.append("  \"params\": {\"N\": ").append(n).append(", \"max_malformed\": ").append(maxMalformed)
                    .append(", \"formula\": \"(1+ln(tf))*ln((N+1)/(df+1))\"},\n");
            sb.append("  \"counters\": {\"lines_read\": ").append(lines)
                    .append(", \"malformed_lines\": ").append(malformed)
                    .append(", \"map_pairs_emitted\": ").append(emitted)
                    .append(", \"terms_seen\": ").append(terms)
                    .append(", \"df_out_of_range\": ").append(dfBad)
                    .append(", \"duplicate_pairs\": ").append(dup)
                    .append(", \"bad_values\": ").append(bad)
                    .append(", \"rows_written\": ").append(written).append("},\n");
            sb.append("  \"invariant_emitted_equals_written\": ").append(invariant).append(",\n");
            sb.append("  \"hadoop_version\": \"").append(esc(VersionInfo.getVersion())).append("\",\n");
            sb.append("  \"started_utc\": \"").append(started).append("\",\n");
            sb.append("  \"finished_utc\": \"").append(Instant.now().toString()).append("\"\n");
            sb.append("}\n");

            FileSystem fs = out.getFileSystem(conf);
            FSDataOutputStream os = fs.create(new Path(out, "_RUN_INFO.json"), false);
            try {
                os.write(sb.toString().getBytes(StandardCharsets.UTF_8));
            } finally {
                os.close();
            }

            if (!valid) {
                System.err.println("MR2 INVALIDE : invariant=" + invariant + " malformed=" + malformed
                        + " df_hors_plage=" + dfBad + " doublons=" + dup + " valeurs_invalides=" + bad
                        + " (voir _RUN_INFO.json)");
                return 3;
            }
            return 0;
        }

        private static long value(Job job, C c) throws IOException {
            return job.getCounters().findCounter(c).getValue();
        }

        private static String esc(String s) {
            return s.replace("\\", "\\\\").replace("\"", "\\\"");
        }
    }

    public static void main(String[] args) throws Exception {
        System.exit(ToolRunner.run(new Configuration(), new Driver(), args));
    }
}
