package tn.isima.p05.mr1;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.List;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.FSDataOutputStream;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;
import org.apache.hadoop.util.VersionInfo;

/**
 * MR1 - frequences lexicales distribuees par produit : ((parent_asin, terme), 1) -> tf_raw.
 * Sortie : parent_asin TAB terme TAB tf_raw.
 *
 * Usage : hadoop jar p05-mr-1.0.0.jar tn.isima.p05.mr1.Mr1Job &lt;entree&gt; &lt;sortie&gt; [run_id]
 * Parametres (-D) : p05.mr1.min_tf (defaut 1), p05.mr1.max_malformed (defaut 0).
 */
public class Mr1Job {

    public static final String MIN_TF = "p05.mr1.min_tf";
    public static final String MAX_MALFORMED = "p05.mr1.max_malformed";

    /** Compteurs de controle : ils servent a prouver l'exactitude de l'agregation. */
    public enum C {
        LINES_READ, MALFORMED_LINES, EMPTY_TOKEN_LINES, MAP_TOKENS_EMITTED,
        REDUCE_TF_WRITTEN, REDUCE_TF_FILTERED, REDUCE_KEYS_WRITTEN, REDUCE_KEYS_FILTERED, INVALID_SUMS
    }

    public static class TokenMapper extends Mapper<LongWritable, Text, Text, LongWritable> {
        private static final LongWritable ONE = new LongWritable(1L);
        private final Text outKey = new Text();

        @Override
        protected void map(LongWritable offset, Text value, Context ctx) throws IOException, InterruptedException {
            ctx.getCounter(C.LINES_READ).increment(1);
            Mr1Logic.Record r = Mr1Logic.parse(value.toString());
            if (r == null) {
                ctx.getCounter(C.MALFORMED_LINES).increment(1);
                return;
            }
            List<String> tokens = Mr1Logic.splitTokens(r.tokens);
            if (tokens.isEmpty()) {
                ctx.getCounter(C.EMPTY_TOKEN_LINES).increment(1);
                return;
            }
            for (String t : tokens) {
                outKey.set(Mr1Logic.compositeKey(r.parentAsin, t));
                ctx.write(outKey, ONE);
            }
            ctx.getCounter(C.MAP_TOKENS_EMITTED).increment(tokens.size());
        }
    }

    /** Combiner : l'addition est associative et commutative, donc l'addition locale est sure. */
    public static class SumCombiner extends Reducer<Text, LongWritable, Text, LongWritable> {
        private final LongWritable total = new LongWritable();

        @Override
        protected void reduce(Text key, Iterable<LongWritable> values, Context ctx)
                throws IOException, InterruptedException {
            long sum = 0L;
            for (LongWritable v : values) {
                sum += v.get();
            }
            total.set(sum);
            ctx.write(key, total);
        }
    }

    public static class SumReducer extends Reducer<Text, LongWritable, Text, LongWritable> {
        private final LongWritable total = new LongWritable();
        private long minTf;

        @Override
        protected void setup(Context ctx) {
            minTf = ctx.getConfiguration().getLong(MIN_TF, 1L);
        }

        @Override
        protected void reduce(Text key, Iterable<LongWritable> values, Context ctx)
                throws IOException, InterruptedException {
            long sum = 0L;
            for (LongWritable v : values) {
                sum += v.get();
            }
            if (sum <= 0L) {
                ctx.getCounter(C.INVALID_SUMS).increment(1);
                return;
            }
            if (Mr1Logic.keep(sum, minTf)) {
                total.set(sum);
                ctx.write(key, total);
                ctx.getCounter(C.REDUCE_TF_WRITTEN).increment(sum);
                ctx.getCounter(C.REDUCE_KEYS_WRITTEN).increment(1);
            } else {
                ctx.getCounter(C.REDUCE_TF_FILTERED).increment(sum);
                ctx.getCounter(C.REDUCE_KEYS_FILTERED).increment(1);
            }
        }
    }

    public static class Driver extends Configured implements Tool {
        @Override
        public int run(String[] args) throws Exception {
            if (args.length < 2 || args.length > 3) {
                System.err.println("Usage: Mr1Job <entree> <sortie> [run_id]  (-D p05.mr1.min_tf=1 -D p05.mr1.max_malformed=0)");
                return 2;
            }
            Configuration conf = getConf();
            Path in = new Path(args[0]);
            Path out = new Path(args[1]);
            String runId = args.length == 3 ? args[2] : "mr1-" + System.currentTimeMillis();
            long minTf = conf.getLong(MIN_TF, 1L);
            long maxMalformed = conf.getLong(MAX_MALFORMED, 0L);
            String started = Instant.now().toString();

            Job job = Job.getInstance(conf, "p05-mr1-" + runId);
            job.setJarByClass(Mr1Job.class);
            job.setMapperClass(TokenMapper.class);
            job.setCombinerClass(SumCombiner.class);
            job.setReducerClass(SumReducer.class);
            job.setOutputKeyClass(Text.class);
            job.setOutputValueClass(LongWritable.class);
            FileInputFormat.addInputPath(job, in);
            FileOutputFormat.setOutputPath(job, out); // echoue si la sortie existe deja : pas d'ecrasement

            if (!job.waitForCompletion(true)) {
                return 1;
            }

            long lines = value(job, C.LINES_READ);
            long malformed = value(job, C.MALFORMED_LINES);
            long emptyLines = value(job, C.EMPTY_TOKEN_LINES);
            long emitted = value(job, C.MAP_TOKENS_EMITTED);
            long written = value(job, C.REDUCE_TF_WRITTEN);
            long filtered = value(job, C.REDUCE_TF_FILTERED);
            long keysWritten = value(job, C.REDUCE_KEYS_WRITTEN);
            long keysFiltered = value(job, C.REDUCE_KEYS_FILTERED);
            long invalid = value(job, C.INVALID_SUMS);

            boolean invariant = emitted == written + filtered;
            boolean valid = invariant && malformed <= maxMalformed && invalid == 0L;

            StringBuilder sb = new StringBuilder();
            sb.append("{\n");
            sb.append("  \"job\": \"MR1\",\n");
            sb.append("  \"run_id\": \"").append(esc(runId)).append("\",\n");
            sb.append("  \"status\": \"").append(valid ? "VALID" : "INVALID").append("\",\n");
            sb.append("  \"input\": \"").append(esc(in.toString())).append("\",\n");
            sb.append("  \"output\": \"").append(esc(out.toString())).append("\",\n");
            sb.append("  \"params\": {\"min_tf\": ").append(minTf).append(", \"max_malformed\": ")
                    .append(maxMalformed).append("},\n");
            sb.append("  \"counters\": {\"lines_read\": ").append(lines)
                    .append(", \"malformed_lines\": ").append(malformed)
                    .append(", \"empty_token_lines\": ").append(emptyLines)
                    .append(", \"map_tokens_emitted\": ").append(emitted)
                    .append(", \"reduce_tf_written\": ").append(written)
                    .append(", \"reduce_tf_filtered\": ").append(filtered)
                    .append(", \"reduce_keys_written\": ").append(keysWritten)
                    .append(", \"reduce_keys_filtered\": ").append(keysFiltered)
                    .append(", \"invalid_sums\": ").append(invalid).append("},\n");
            sb.append("  \"invariant_emitted_equals_written_plus_filtered\": ").append(invariant).append(",\n");
            sb.append("  \"hadoop_version\": \"").append(esc(VersionInfo.getVersion())).append("\",\n");
            sb.append("  \"started_utc\": \"").append(started).append("\",\n");
            sb.append("  \"finished_utc\": \"").append(Instant.now().toString()).append("\"\n");
            sb.append("}\n");

            FileSystem fs = out.getFileSystem(conf);
            // Le prefixe _ fait ignorer ce fichier par les jobs suivants (FileInputFormat).
            FSDataOutputStream os = fs.create(new Path(out, "_RUN_INFO.json"), false);
            try {
                os.write(sb.toString().getBytes(StandardCharsets.UTF_8));
            } finally {
                os.close();
            }

            if (!valid) {
                System.err.println("MR1 INVALIDE : invariant=" + invariant + " malformed=" + malformed
                        + " invalid_sums=" + invalid + " (voir _RUN_INFO.json)");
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
