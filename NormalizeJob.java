package com.diabetes.preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.GenericOptionsParser;

public class NormalizeJob {

    public static boolean run(Configuration baseConf, String input, String output, String stats)
            throws Exception {
        Configuration conf = new Configuration(baseConf);
        conf.set(NormalizeMapper.STATS_PATH_CONF_KEY, stats);

        Path out = new Path(output);
        out.getFileSystem(conf).delete(out, true);

        Job job = Job.getInstance(conf, "Diabetes Normalize: " + input);
        job.setJarByClass(NormalizeJob.class);
        job.setMapperClass(NormalizeMapper.class);
        job.setNumReduceTasks(0);
        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(input));
        FileOutputFormat.setOutputPath(job, out);
        return job.waitForCompletion(true);
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        boolean ok;
        if (a.length == 3) {
            ok = run(conf, a[0], a[1], a[2]);
        } else if (a.length == 0) {
            ok = run(conf, "/diabetes/split/train", "/diabetes/normalized/train", "/diabetes/stats")
                    && run(conf, "/diabetes/split/test", "/diabetes/normalized/test", "/diabetes/stats");
        } else {
            System.err.println("Usage: NormalizeJob [<input> <output> <statsDir>]");
            System.exit(2);
            return;
        }
        System.exit(ok ? 0 : 1);
    }
}
