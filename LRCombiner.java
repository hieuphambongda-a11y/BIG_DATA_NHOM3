package com.diabetes.training;

import java.io.IOException;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

// Cong gop gradient tren may Map (chi cong, khong chia)
public class LRCombiner extends Reducer<Text, GradientWritable, Text, GradientWritable> {

    @Override
    protected void reduce(Text key, Iterable<GradientWritable> values, Context context)
            throws IOException, InterruptedException {
        int size = context.getConfiguration().get("weights").split(",").length;
        GradientWritable sum = new GradientWritable(size);
        for (GradientWritable v : values) sum.add(v);
        context.write(key, sum);
    }
}
