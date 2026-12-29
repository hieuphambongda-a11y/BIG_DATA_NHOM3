package com.diabetes.training;

import java.io.IOException;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

// Cong toan bo gradient roi cap nhat w dung mot lan (Batch Gradient Descent)
public class LRReducer extends Reducer<Text, GradientWritable, NullWritable, Text> {

    @Override
    protected void reduce(Text key, Iterable<GradientWritable> values, Context context)
            throws IOException, InterruptedException {
        Configuration conf = context.getConfiguration();
        String[] w = conf.get("weights").split(",");
        double lr = conf.getDouble("learningRate", TrainingJob.DEFAULT_LEARNING_RATE);

        GradientWritable sum = new GradientWritable(w.length);
        for (GradientWritable v : values) sum.add(v);

        StringBuilder newW = new StringBuilder();
        for (int i = 0; i < w.length; i++) {
            if (i > 0) newW.append(',');
            newW.append(Double.parseDouble(w[i]) - lr * sum.grad[i] / sum.count);
        }
        // "loss w0,...,wn" (loss cua w cu)
        context.write(NullWritable.get(), new Text(sum.loss / sum.count + " " + newW));
    }
}
