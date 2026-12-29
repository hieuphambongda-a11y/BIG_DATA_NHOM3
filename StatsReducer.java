package com.diabetes.preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

public class StatsReducer extends Reducer<IntWritable, Text, IntWritable, Text> {

    // Cong (n, tong, tong binh phuong) tu cac ban ghi "n,sum,sumSq"
    private static double[] sum(Iterable<Text> values) {
        double[] total = new double[3];
        for (Text val : values) {
            String[] t = val.toString().split(",");
            for (int i = 0; i < 3; i++) total[i] += Double.parseDouble(t[i]);
        }
        return total;
    }

    // Combiner: chi cong gop, giu nguyen dinh dang
    public static class StatsCombiner extends Reducer<IntWritable, Text, IntWritable, Text> {
        @Override
        protected void reduce(IntWritable key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {
            double[] s = sum(values);
            context.write(key, new Text((long) s[0] + "," + s[1] + "," + s[2]));
        }
    }

    @Override
    protected void reduce(IntWritable key, Iterable<Text> values, Context context)
            throws IOException, InterruptedException {
        double[] s = sum(values);
        double mean = s[1] / s[0];
        double std = Math.sqrt(Math.max(0.0, s[2] / s[0] - mean * mean));
        context.write(key, new Text(mean + "," + std));
    }
}
