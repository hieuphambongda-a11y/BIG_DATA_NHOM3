package preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

public class SplitJob_Hung extends Configured implements Tool {

    @Override
    public int run(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: SplitJob <inputPath> <outputPath> [trainRatio] [seed]");
            return 1;
        }

        Configuration conf = getConf();
        if (args.length >= 3) {
            conf.setDouble(SplitMapper_Hung.TRAIN_RATIO_KEY, Double.parseDouble(args[2]));
        }
        if (args.length >= 4) {
            conf.setLong(SplitMapper_Hung.SEED_KEY, Long.parseLong(args[3]));
        }

        Job job = Job.getInstance(conf, "Diabetes Train/Test Split Job");
        job.setJarByClass(SplitJob_Hung.class);

        job.setMapperClass(SplitMapper_Hung.class);
        job.setNumReduceTasks(0);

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
            System.out.println("=== SPLIT JOB SUMMARY ===");
            System.out.println("TOTAL_INPUT   : " + c.findCounter(SplitMapper_Hung.SplitCounter.TOTAL_INPUT).getValue());
            System.out.println("TRAIN_RECORDS : " + c.findCounter(SplitMapper_Hung.SplitCounter.TRAIN_RECORDS).getValue());
            System.out.println("TEST_RECORDS  : " + c.findCounter(SplitMapper_Hung.SplitCounter.TEST_RECORDS).getValue());
        }
        return success ? 0 : 1;
    }

    public static void main(String[] args) throws Exception {
        int exitCode = ToolRunner.run(new Configuration(), new SplitJob_Hung(), args);
        System.exit(exitCode);
    }
}