package preprocessing;

import common.Constants;
import common.Constants.SplitCounter;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;

public class SplitJob {
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: SplitJob <cleanedInputPath> <splitOutputPath> [trainRatio]");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        double ratio = (args.length >= 3)
                ? Double.parseDouble(args[2])
                : Constants.DEFAULT_TRAIN_RATIO;
        conf.setDouble(Constants.TRAIN_RATIO_KEY, ratio);

        Job job = Job.getInstance(conf, "Diabetes Train Test Split Job (80/20)");
        job.setJarByClass(SplitJob.class);

        job.setMapperClass(SplitMapper.class);
        job.setReducerClass(SplitReducer.class);
        job.setNumReduceTasks(1);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        MultipleOutputs.addNamedOutput(
                job, "train", TextOutputFormat.class, NullWritable.class, Text.class);
        MultipleOutputs.addNamedOutput(
                job, "test", TextOutputFormat.class, NullWritable.class, Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        boolean success = job.waitForCompletion(true);
        if (success) {
            Counters counters = job.getCounters();
            System.out.println("=== SPLIT JOB SUMMARY ===");
            System.out.println("TRAIN_RECORDS: "
                    + counters.findCounter(SplitCounter.TRAIN_RECORDS).getValue());
            System.out.println("TEST_RECORDS: "
                    + counters.findCounter(SplitCounter.TEST_RECORDS).getValue());
        }
        System.exit(success ? 0 : 1);
    }
}