package com.diabetes.preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.GenericOptionsParser;

public class CleanJob {

    public static boolean run(Configuration conf, String input, String output) throws Exception {
        Job job = Job.getInstance(conf, "Diabetes Clean Job");
        job.setJarByClass(CleanJob.class);
        job.setMapperClass(CleanMapper.class);
        job.setNumReduceTasks(0);
        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(input));
        Path out = new Path(output);
        out.getFileSystem(conf).delete(out, true);
        FileOutputFormat.setOutputPath(job, out);

        boolean success = job.waitForCompletion(true);
        if (success) {
            Counters c = job.getCounters();
            System.out.println("=== CLEAN JOB SUMMARY ===");
            for (CleanMapper.CleanCounter k : CleanMapper.CleanCounter.values()) {
                System.out.println(k.name() + " : " + c.findCounter(k).getValue());
            }
        }
        return success;
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        if (a.length != 2) {
            System.err.println("Usage: CleanJob <input> <output>");
            System.exit(2);
        }
        System.exit(run(conf, a[0], a[1]) ? 0 : 1);
    }
}
