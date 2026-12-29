package com.diabetes.preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.GenericOptionsParser;

public class StatsJob {

    public static boolean run(Configuration conf, String input, String output) throws Exception {
        Path out = new Path(output);
        out.getFileSystem(conf).delete(out, true);

        Job job = Job.getInstance(conf, "Diabetes Feature Stats");
        job.setJarByClass(StatsJob.class);
        job.setMapperClass(StatsMapper.class);
        job.setCombinerClass(StatsReducer.StatsCombiner.class);
        job.setReducerClass(StatsReducer.class);
        job.setNumReduceTasks(1);
        job.setOutputKeyClass(IntWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(input));
        FileOutputFormat.setOutputPath(job, out);
        return job.waitForCompletion(true);
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        String input = a.length >= 1 ? a[0] : "/diabetes/split/train";
        String output = a.length >= 2 ? a[1] : "/diabetes/stats";
        System.exit(run(conf, input, output) ? 0 : 1);
    }
}
