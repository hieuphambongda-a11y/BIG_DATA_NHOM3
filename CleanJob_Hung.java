package preprocessing;

import common.Constants.CleanCounter;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class CleanJob {
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: CleanJob <inputPath> <outputPath>");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "Diabetes Data Cleaning Job");
        job.setJarByClass(CleanJob.class);

        job.setMapperClass(CleanMapper.class);
        job.setReducerClass(CleanReducer.class);
        job.setNumReduceTasks(1);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        boolean success = job.waitForCompletion(true);
        if (success) {
            Counters counters = job.getCounters();
            System.out.println("=== CLEAN JOB SUMMARY ===");
            for (CleanCounter c : CleanCounter.values()) {
                System.out.println(c.name() + ": " + counters.findCounter(c).getValue());
            }
        }
        System.exit(success ? 0 : 1);
    }
}