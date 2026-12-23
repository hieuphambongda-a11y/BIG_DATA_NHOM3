package preprocessing;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

public class SplitJob_Hung extends Configured implements Tool {

    public enum SplitResultCounter {
        TRAIN_RECORDS,
        TEST_RECORDS,
        TRAIN_LABEL_1,
        TRAIN_LABEL_3,
        TEST_LABEL_1,
        TEST_LABEL_3
    }

    public static class StratifiedReducer extends Reducer<Text, Text, NullWritable, Text> {
        private MultipleOutputs<NullWritable, Text> multipleOutputs;
        private double trainRatio;
        private long seed;
        private final Text outLine = new Text();

        @Override
        protected void setup(Context context) throws IOException, InterruptedException {
            Configuration conf = context.getConfiguration();
            trainRatio = conf.getDouble(
                    SplitMapper_Hung.TRAIN_RATIO_KEY,
                    SplitMapper_Hung.DEFAULT_TRAIN_RATIO);
            if (trainRatio <= 0.0 || trainRatio >= 1.0) {
                trainRatio = SplitMapper_Hung.DEFAULT_TRAIN_RATIO;
            }
            seed = conf.getLong(SplitMapper_Hung.SEED_KEY, SplitMapper_Hung.DEFAULT_SEED);
            multipleOutputs = new MultipleOutputs<>(context);
        }

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {
            String label = key.toString().trim();
            List<String> bucket = new ArrayList<>();
            for (Text val : values) {
                bucket.add(val.toString());
            }

            Collections.sort(bucket);
            Collections.shuffle(bucket, new Random(seed ^ label.hashCode()));

            int total = bucket.size();
            int trainCount = (int) Math.round(total * trainRatio);

            for (int i = 0; i < total; i++) {
                outLine.set(bucket.get(i));
                if (i < trainCount) {
                    multipleOutputs.write("train", NullWritable.get(), outLine, "train/part");
                    context.getCounter(SplitResultCounter.TRAIN_RECORDS).increment(1);
                    if ("1".equals(label)) {
                        context.getCounter(SplitResultCounter.TRAIN_LABEL_1).increment(1);
                    } else if ("3".equals(label)) {
                        context.getCounter(SplitResultCounter.TRAIN_LABEL_3).increment(1);
                    }
                } else {
                    multipleOutputs.write("test", NullWritable.get(), outLine, "test/part");
                    context.getCounter(SplitResultCounter.TEST_RECORDS).increment(1);
                    if ("1".equals(label)) {
                        context.getCounter(SplitResultCounter.TEST_LABEL_1).increment(1);
                    } else if ("3".equals(label)) {
                        context.getCounter(SplitResultCounter.TEST_LABEL_3).increment(1);
                    }
                }
            }
        }

        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            if (multipleOutputs != null) {
                multipleOutputs.close();
            }
        }
    }

    @Override
    public int run(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: SplitJob_Hung <inputPath> <outputPath> [trainRatio] [seed]");
            return 1;
        }

        Configuration conf = getConf();
        double trainRatio = (args.length >= 3)
                ? Double.parseDouble(args[2])
                : SplitMapper_Hung.DEFAULT_TRAIN_RATIO;
        long seed = (args.length >= 4)
                ? Long.parseLong(args[3])
                : SplitMapper_Hung.DEFAULT_SEED;

        conf.setDouble(SplitMapper_Hung.TRAIN_RATIO_KEY, trainRatio);
        conf.setLong(SplitMapper_Hung.SEED_KEY, seed);

        Job job = Job.getInstance(conf, "Diabetes Stratified Split Job");
        job.setJarByClass(SplitJob_Hung.class);

        job.setMapperClass(SplitMapper_Hung.class);
        job.setReducerClass(StratifiedReducer.class);
        job.setNumReduceTasks(1);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        MultipleOutputs.addNamedOutput(job, "train", TextOutputFormat.class, NullWritable.class, Text.class);
        MultipleOutputs.addNamedOutput(job, "test", TextOutputFormat.class, NullWritable.class, Text.class);
        MultipleOutputs.setCountersEnabled(job, true);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        boolean success = job.waitForCompletion(true);
        if (success) {
            Counters c = job.getCounters();
            System.out.println("=== STRATIFIED SPLIT SUMMARY ===");
            System.out.println("SEED          : " + seed);
            System.out.println("TRAIN_RATIO   : " + trainRatio);
            System.out.println("TRAIN_RECORDS : " + c.findCounter(SplitResultCounter.TRAIN_RECORDS).getValue());
            System.out.println("  - label 1   : " + c.findCounter(SplitResultCounter.TRAIN_LABEL_1).getValue());
            System.out.println("  - label 3   : " + c.findCounter(SplitResultCounter.TRAIN_LABEL_3).getValue());
            System.out.println("TEST_RECORDS  : " + c.findCounter(SplitResultCounter.TEST_RECORDS).getValue());
            System.out.println("  - label 1   : " + c.findCounter(SplitResultCounter.TEST_LABEL_1).getValue());
            System.out.println("  - label 3   : " + c.findCounter(SplitResultCounter.TEST_LABEL_3).getValue());
        }
        return success ? 0 : 1;
    }

    public static void main(String[] args) throws Exception {
        int exitCode = ToolRunner.run(new Configuration(), new SplitJob_Hung(), args);
        System.exit(exitCode);
    }
}
