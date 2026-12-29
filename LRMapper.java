package com.diabetes.training;

import java.io.IOException;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

// Tinh gradient tung dong (khong cap nhat w). Nhan: 1 = co benh, 3 = khong
public class LRMapper extends Mapper<LongWritable, Text, Text, GradientWritable> {

    public enum TrainCounter { TOTAL_RECORDS, INVALID_RECORDS }

    private static final Text KEY = new Text("g");
    private double[] w;

    @Override
    protected void setup(Context context) {
        String[] s = context.getConfiguration().get("weights").split(",");
        w = new double[s.length];
        for (int i = 0; i < s.length; i++) w[i] = Double.parseDouble(s[i]);
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String[] f = value.toString().trim().split(",");
        if (f.length != w.length) {
            context.getCounter(TrainCounter.INVALID_RECORDS).increment(1);
            return;
        }

        double y = Math.round(Double.parseDouble(f[0])) == 1 ? 1.0 : 0.0;
        double z = w[0];
        double[] x = new double[w.length];
        x[0] = 1.0;
        for (int i = 1; i < w.length; i++) {
            x[i] = Double.parseDouble(f[i]);
            z += w[i] * x[i];
        }
        double p = 1.0 / (1.0 + Math.exp(-z));

        GradientWritable g = new GradientWritable(w.length);
        for (int i = 0; i < w.length; i++) g.grad[i] = (p - y) * x[i];
        double pc = Math.min(Math.max(p, 1e-10), 1 - 1e-10);
        g.loss = -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
        g.count = 1;

        context.getCounter(TrainCounter.TOTAL_RECORDS).increment(1);
        context.write(KEY, g);
    }
}
