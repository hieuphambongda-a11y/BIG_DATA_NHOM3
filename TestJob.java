package com.diabetes.testing;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.DoubleWritable;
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

public class TestJob {

    public static final String NAMED_PREDICTIONS = "predictions";
    public static final String NAMED_METRICS = "metrics";

    public static boolean run(Configuration baseConf, String testInput, String model, String output)
            throws Exception {
        Configuration conf = new Configuration(baseConf);
        conf.set(TestMapper.CONF_MODEL_PATH, model);

        Path out = new Path(output);
        FileSystem fs = out.getFileSystem(conf);
        fs.delete(out, true);

        Job job = Job.getInstance(conf, "Diabetes LR - Testing");
        job.setJarByClass(TestJob.class);
        job.setMapperClass(TestMapper.class);
        job.setReducerClass(TestReducer.class);
        job.setNumReduceTasks(1);
        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(DoubleWritable.class);
        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(testInput));
        FileOutputFormat.setOutputPath(job, out);
        LazyOutputFormat.setOutputFormatClass(job, TextOutputFormat.class);
        MultipleOutputs.addNamedOutput(job, NAMED_METRICS, TextOutputFormat.class,
                NullWritable.class, Text.class);
        MultipleOutputs.addNamedOutput(job, NAMED_PREDICTIONS, TextOutputFormat.class,
                NullWritable.class, Text.class);

        boolean ok = job.waitForCompletion(true);
        if (ok) {
            Counters c = job.getCounters();
            System.out.println("Test records   : "
                    + c.findCounter(TestMapper.TestCounter.TOTAL_RECORDS).getValue());
            System.out.println("Invalid records: "
                    + c.findCounter(TestMapper.TestCounter.INVALID_RECORDS).getValue());
            print(fs, new Path(out, "metrics/part-r-00000"));
        }
        return ok;
    }

    private static void print(FileSystem fs, Path file) throws IOException {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(fs.open(file), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) System.out.println(line);
        }
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        if (a.length != 0 && a.length != 3 && a.length != 4) {
            System.err.println("Usage: TestJob [<testInput> <model> <output> [threshold]]");
            System.exit(2);
        }
        String input = a.length == 0 ? "/diabetes/normalized/test" : a[0];
        String model = a.length == 0 ? "/diabetes/model/final" : a[1];
        String output = a.length == 0 ? "/diabetes/evaluation" : a[2];
        if (a.length == 4) conf.setDouble(TestMapper.CONF_THRESHOLD, Double.parseDouble(a[3]));
        System.exit(run(conf, input, model, output) ? 0 : 1);
    }
}
