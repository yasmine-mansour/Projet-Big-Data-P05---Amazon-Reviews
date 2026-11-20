package tn.isima.p05.mr3;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Instant;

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
 * MR3 - profils mensuels des notes par produit : ((parent_asin, mois), (1, note, low, neutral, high)).
 * Entree : silver ratings.tsv (review_key TAB parent_asin TAB YYYY-MM TAB rating).
 * Sortie : parent_asin TAB mois TAB n_avis TAB somme_notes TAB moyenne TAB n_low TAB n_neutral TAB n_high.
 * Un mois sans avis n'est PAS ecrit : c'est une absence, jamais une note nulle.
 *
 * Usage : hadoop jar p05-mr-1.0.0.jar tn.isima.p05.mr3.Mr3Job [-D p05.mr3.max_rejected=0]
 *         [-D p05.mr3.source_silver_run=dev2_r00200] &lt;entree&gt; &lt;sortie&gt; [run_id]
 */
public class Mr3Job {

    public static final String MAX_REJECTED = "p05.mr3.max_rejected";
    public static final String SOURCE_RUN = "p05.mr3.source_silver_run";

    public enum C {
        LINES_READ, MALFORMED_LINES, BAD_MONTH_LINES, RATING_OUT_OF_RANGE_LINES, MAP_REVIEWS_ACCEPTED,
        REDUCE_REVIEWS_WRITTEN, REDUCE_KEYS_WRITTEN, CLASS_SUM_MISMATCH, MEAN_OUT_OF_RANGE
    }

    public static class ReviewMapper extends Mapper<LongWritable, Text, Text, Mr3Stats> {
        private final Text outKey = new Text();
        private final Mr3Stats outValue = new Mr3Stats();

        @Override
        protected void map(LongWritable offset, Text value, Context ctx) throws IOException, InterruptedException {
            ctx.getCounter(C.LINES_READ).increment(1);
            Mr3Logic.Parsed p = Mr3Logic.parse(value.toString());
            if (p.review == null) {
                switch (p.reject) {
                    case BAD_MONTH:
                        ctx.getCounter(C.BAD_MONTH_LINES).increment(1);
                        break;
                    case RATING_OUT_OF_RANGE:
                        ctx.getCounter(C.RATING_OUT_OF_RANGE_LINES).increment(1);
                        break;
                    default:
                        ctx.getCounter(C.MALFORMED_LINES).increment(1);
                        break;
                }
                return;
            }
            outKey.set(p.review.parentAsin + "\t" + p.review.month);
            outValue.setSingle(p.review.ratingTenths);
            ctx.write(outKey, outValue);
            ctx.getCounter(C.MAP_REVIEWS_ACCEPTED).increment(1);
        }
    }

    /** Combiner : somme des compteurs et des notes (jamais de moyenne de moyennes). */
    public static class StatsCombiner extends Reducer<Text, Mr3Stats, Text, Mr3Stats> {
        private final Mr3Stats total = new Mr3Stats();

        @Override
        protected void reduce(Text key, Iterable<Mr3Stats> values, Context ctx)
                throws IOException, InterruptedException {
            total.clear();
            for (Mr3Stats v : values) {
                total.merge(v);
            }
            ctx.write(key, total);
        }
    }

    public static class StatsReducer extends Reducer<Text, Mr3Stats, Text, Text> {
        private final Mr3Stats total = new Mr3Stats();
        private final Text outValue = new Text();

        @Override
        protected void reduce(Text key, Iterable<Mr3Stats> values, Context ctx)
                throws IOException, InterruptedException {
            total.clear();
            for (Mr3Stats v : values) {
                total.merge(v);
            }
            if (total.count <= 0L || total.low + total.neutral + total.high != total.count) {
                ctx.getCounter(C.CLASS_SUM_MISMATCH).increment(1);
                return;
            }
            double mean = Mr3Logic.mean(total.sumTenths, total.count);
            if (mean < 1.0 || mean > 5.0) {
                ctx.getCounter(C.MEAN_OUT_OF_RANGE).increment(1);
                return;
            }
            outValue.set(total.count + "\t" + Mr3Logic.formatSum(total.sumTenths) + "\t"
                    + Mr3Logic.formatMean(mean) + "\t" + total.low + "\t" + total.neutral + "\t" + total.high);
            ctx.write(key, outValue);
            ctx.getCounter(C.REDUCE_REVIEWS_WRITTEN).increment(total.count);
            ctx.getCounter(C.REDUCE_KEYS_WRITTEN).increment(1);
        }
    }

    public static class Driver extends Configured implements Tool {
        @Override
        public int run(String[] args) throws Exception {
            if (args.length < 2 || args.length > 3) {
                System.err.println("Usage: Mr3Job <entree ratings> <sortie> [run_id]  (-D p05.mr3.max_rejected=0)");
                return 2;
            }
            Configuration conf = getConf();
            Path in = new Path(args[0]);
            Path out = new Path(args[1]);
            String runId = args.length == 3 ? args[2] : "mr3-" + System.currentTimeMillis();
            long maxRejected = conf.getLong(MAX_REJECTED, 0L);
            String sourceRun = conf.get(SOURCE_RUN, "");
            String started = Instant.now().toString();

            Job job = Job.getInstance(conf, "p05-mr3-" + runId);
            job.setJarByClass(Mr3Job.class);
            job.setMapperClass(ReviewMapper.class);
            job.setCombinerClass(StatsCombiner.class);
            job.setReducerClass(StatsReducer.class);
            job.setMapOutputKeyClass(Text.class);
            job.setMapOutputValueClass(Mr3Stats.class);
            job.setOutputKeyClass(Text.class);
            job.setOutputValueClass(Text.class);
            FileInputFormat.addInputPath(job, in);
            FileOutputFormat.setOutputPath(job, out); // echoue si la sortie existe deja

            if (!job.waitForCompletion(true)) {
                return 1;
            }

            long lines = value(job, C.LINES_READ);
            long malformed = value(job, C.MALFORMED_LINES);
            long badMonth = value(job, C.BAD_MONTH_LINES);
            long badRating = value(job, C.RATING_OUT_OF_RANGE_LINES);
            long accepted = value(job, C.MAP_REVIEWS_ACCEPTED);
            long written = value(job, C.REDUCE_REVIEWS_WRITTEN);
            long keys = value(job, C.REDUCE_KEYS_WRITTEN);
            long mismatch = value(job, C.CLASS_SUM_MISMATCH);
            long meanBad = value(job, C.MEAN_OUT_OF_RANGE);
            long rejected = malformed + badMonth + badRating;

            boolean invariant = accepted == written && lines == accepted + rejected;
            boolean valid = invariant && rejected <= maxRejected && mismatch == 0L && meanBad == 0L;

            StringBuilder sb = new StringBuilder();
            sb.append("{\n");
            sb.append("  \"job\": \"MR3\",\n");
            sb.append("  \"run_id\": \"").append(esc(runId)).append("\",\n");
            sb.append("  \"status\": \"").append(valid ? "VALID" : "INVALID").append("\",\n");
            sb.append("  \"input\": \"").append(esc(in.toString())).append("\",\n");
            sb.append("  \"source_silver_run\": \"").append(esc(sourceRun)).append("\",\n");
            sb.append("  \"output\": \"").append(esc(out.toString())).append("\",\n");
            sb.append("  \"params\": {\"max_rejected\": ").append(maxRejected)
                    .append(", \"classes\": \"low<2.5<=neutral<3.5<=high\"},\n");
            sb.append("  \"counters\": {\"lines_read\": ").append(lines)
                    .append(", \"malformed_lines\": ").append(malformed)
                    .append(", \"bad_month_lines\": ").append(badMonth)
                    .append(", \"rating_out_of_range_lines\": ").append(badRating)
                    .append(", \"map_reviews_accepted\": ").append(accepted)
                    .append(", \"reduce_reviews_written\": ").append(written)
                    .append(", \"reduce_keys_written\": ").append(keys)
                    .append(", \"class_sum_mismatch\": ").append(mismatch)
                    .append(", \"mean_out_of_range\": ").append(meanBad).append("},\n");
            sb.append("  \"invariant_lines_equal_accepted_plus_rejected_and_accepted_equals_written\": ")
                    .append(invariant).append(",\n");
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
                System.err.println("MR3 INVALIDE : rejetes=" + rejected + " (malformes=" + malformed
                        + ", mois=" + badMonth + ", notes hors plage=" + badRating + ") invariant=" + invariant
                        + " classes_incoherentes=" + mismatch + " moyennes_hors_plage=" + meanBad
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
