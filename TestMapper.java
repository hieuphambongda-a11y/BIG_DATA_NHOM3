package com.diabetes.testing;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.DoubleWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;

// Du doan tung dong test, gop cuc bo TP/TN/FP/FN/LOSS
public class TestMapper extends Mapper<LongWritable, Text, Text, DoubleWritable> {

    public static final String CONF_MODEL_PATH = "diabetes.test.model.path";
    public static final String CONF_THRESHOLD = "diabetes.test.threshold";

    public enum TestCounter { TOTAL_RECORDS, INVALID_RECORDS }

    private static final int NUM_FEATURES = 7;
    private static final double EPS = 1e-15;

    private double[] w;
    private double threshold;
    private MultipleOutputs<Text, DoubleWritable> mos;
    private long tp, tn, fp, fn;
    private double lossSum;

    @Override
    protected void setup(Context context) throws IOException, InterruptedException {
        Configuration conf = context.getConfiguration();
        threshold = conf.getDouble(CONF_THRESHOLD, 0.5);
        w = loadWeights(conf, new Path(conf.get(CONF_MODEL_PATH)));
        mos = new MultipleOutputs<Text, DoubleWritable>(context);
    }

    // Doc 1 dong "w0,...,w7"; neu truyen thu muc thi doc weights.txt ben trong
    private static double[] loadWeights(Configuration conf, Path path) throws IOException {
        FileSystem fs = path.getFileSystem(conf);
        if (fs.getFileStatus(path).isDirectory()) path = new Path(path, "weights.txt");
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(fs.open(path), StandardCharsets.UTF_8))) {
            String line = br.readLine();
            String[] s = line == null ? new String[0] : line.trim().split(",");
            if (s.length != NUM_FEATURES + 1) {
                throw new IOException("Mo hinh phai co " + (NUM_FEATURES + 1) + " trong so: " + path);
            }
            double[] w = new double[s.length];
            for (int i = 0; i < s.length; i++) w[i] = Double.parseDouble(s[i]);
            return w;
        }
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String[] f = value.toString().trim().split(",");
        if (f.length != NUM_FEATURES + 1) {
            context.getCounter(TestCounter.INVALID_RECORDS).increment(1);
            return;
        }

        int actual = Math.round(Double.parseDouble(f[0])) == 1 ? 1 : 0;
        double z = w[0];
        for (int j = 1; j <= NUM_FEATURES; j++) z += w[j] * Double.parseDouble(f[j]);
        double p = 1.0 / (1.0 + Math.exp(-z));
        int predicted = p >= threshold ? 1 : 0;

        if (actual == 1 && predicted == 1) tp++;
        else if (actual == 0 && predicted == 0) tn++;
        else if (actual == 0) fp++;
        else fn++;

        double pc = Math.min(Math.max(p, EPS), 1.0 - EPS);
        lossSum -= actual * Math.log(pc) + (1 - actual) * Math.log(1.0 - pc);
        context.getCounter(TestCounter.TOTAL_RECORDS).increment(1);

        String out = String.format(Locale.US, "%d,%d,%.6f", actual, predicted, p);
        mos.write(TestJob.NAMED_PREDICTIONS, NullWritable.get(), new Text(out), "predictions/part");
    }

    @Override
    protected void cleanup(Context context) throws IOException, InterruptedException {
        context.write(new Text("TP"), new DoubleWritable(tp));
        context.write(new Text("TN"), new DoubleWritable(tn));
        context.write(new Text("FP"), new DoubleWritable(fp));
        context.write(new Text("FN"), new DoubleWritable(fn));
        context.write(new Text("LOSS"), new DoubleWritable(lossSum));
        mos.close();
    }
}
