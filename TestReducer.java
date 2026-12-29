package com.diabetes.testing;

import java.io.IOException;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import org.apache.hadoop.io.DoubleWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;

public class TestReducer extends Reducer<Text, DoubleWritable, NullWritable, Text> {

    private final Map<String, Double> total = new HashMap<String, Double>();
    private MultipleOutputs<NullWritable, Text> mos;

    @Override
    protected void setup(Context context) {
        mos = new MultipleOutputs<NullWritable, Text>(context);
    }

    @Override
    protected void reduce(Text key, Iterable<DoubleWritable> values, Context context)
            throws IOException, InterruptedException {
        double sum = 0.0;
        for (DoubleWritable v : values) sum += v.get();
        total.put(key.toString(), sum);
    }

    @Override
    protected void cleanup(Context context) throws IOException, InterruptedException {
        double tp = total.getOrDefault("TP", 0.0), tn = total.getOrDefault("TN", 0.0);
        double fp = total.getOrDefault("FP", 0.0), fn = total.getOrDefault("FN", 0.0);
        double n = tp + tn + fp + fn;
        double precision = div(tp, tp + fp);
        double recall = div(tp, tp + fn);

        write("=== CONFUSION MATRIX (positive = 1: diabetes) ===");
        write("\t\tPred_0\tPred_1");
        write("Actual_0\t" + (long) tn + "\t" + (long) fp);
        write("Actual_1\t" + (long) fn + "\t" + (long) tp);
        write("=== METRICS ===");
        write("Total\t" + (long) n);
        metric("Accuracy", div(tp + tn, n));
        metric("Precision", precision);
        metric("Recall", recall);
        metric("Specificity", div(tn, tn + fp));
        metric("F1", div(2 * precision * recall, precision + recall));
        metric("LogLoss", div(total.getOrDefault("LOSS", 0.0), n));
        mos.close();
    }

    private void metric(String name, double v)
            throws IOException, InterruptedException {
        write(String.format(Locale.US, "%s\t%.4f", name, v));
    }

    private void write(String line) throws IOException, InterruptedException {
        mos.write(TestJob.NAMED_METRICS, NullWritable.get(), new Text(line), "metrics/part");
    }

    private static double div(double a, double b) {
        return b == 0.0 ? 0.0 : a / b;
    }
}
