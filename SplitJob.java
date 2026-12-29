package com.diabetes.preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.LazyOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.util.GenericOptionsParser;

public class SplitJob {

    public static boolean run(Configuration baseConf, String input, String output,
            double ratio, long seed) throws Exception {
        if (ratio <= 0 || ratio >= 1) throw new IllegalArgumentException("trainRatio phai trong (0,1)");
        Configuration conf = new Configuration(baseConf);
        conf.setDouble(SplitMapper.TRAIN_RATIO_KEY, ratio);
        conf.setLong(SplitMapper.SEED_KEY, seed);

        Job job = Job.getInstance(conf, "Diabetes Split Job");
        job.setJarByClass(SplitJob.class);
        job.setMapperClass(SplitMapper.class);
        job.setNumReduceTasks(0);
        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        LazyOutputFormat.setOutputFormatClass(job, TextOutputFormat.class);
        MultipleOutputs.addNamedOutput(job, "train", TextOutputFormat.class, NullWritable.class, Text.class);
        MultipleOutputs.addNamedOutput(job, "test", TextOutputFormat.class, NullWritable.class, Text.class);

        FileInputFormat.addInputPath(job, new Path(input));
        Path out = new Path(output);
        out.getFileSystem(conf).delete(out, true);
        FileOutputFormat.setOutputPath(job, out);

        boolean success = job.waitForCompletion(true);
        if (success) {
            Counters c = job.getCounters();
            System.out.println("=== SPLIT SUMMARY ===");
            for (SplitMapper.SplitCounter k : SplitMapper.SplitCounter.values()) {
                System.out.println(k.name() + " : " + c.findCounter(k).getValue());
            }
        }
        return success;
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        if (a.length < 2 || a.length > 4) {
            System.err.println("Usage: SplitJob <input> <output> [trainRatio] [seed]");
            System.exit(2);
        }
        double ratio = a.length >= 3 ? Double.parseDouble(a[2]) : SplitMapper.DEFAULT_TRAIN_RATIO;
        long seed = a.length >= 4 ? Long.parseLong(a[3]) : SplitMapper.DEFAULT_SEED;
        System.exit(run(conf, a[0], a[1], ratio, seed) ? 0 : 1);
    }
}
