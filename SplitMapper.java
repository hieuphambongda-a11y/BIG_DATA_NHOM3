package com.diabetes.preprocessing;

import java.io.IOException;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;

// Map-only: h = hash(dong + seed) mod 10000; h < 8000 -> train, nguoc lai -> test
public class SplitMapper extends Mapper<LongWritable, Text, NullWritable, Text> {

    public static final String TRAIN_RATIO_KEY = "diabetes.split.train.ratio";
    public static final String SEED_KEY = "diabetes.split.seed";
    public static final double DEFAULT_TRAIN_RATIO = 0.8;
    public static final long DEFAULT_SEED = 42L;

    public enum SplitCounter { TOTAL_INPUT, TRAIN_RECORDS, TEST_RECORDS }

    private MultipleOutputs<NullWritable, Text> mos;
    private long threshold;
    private long seed;

    @Override
    protected void setup(Context context) {
        Configuration conf = context.getConfiguration();
        double ratio = conf.getDouble(TRAIN_RATIO_KEY, DEFAULT_TRAIN_RATIO);
        threshold = Math.round(ratio * 10000);
        seed = conf.getLong(SEED_KEY, DEFAULT_SEED);
        mos = new MultipleOutputs<NullWritable, Text>(context);
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String line = value.toString().trim();
        if (line.isEmpty()) return;
        context.getCounter(SplitCounter.TOTAL_INPUT).increment(1);

        int h = Math.floorMod((line + seed).hashCode(), 10000);
        boolean train = h < threshold;
        String name = train ? "train" : "test";
        mos.write(name, NullWritable.get(), new Text(line), name + "/part");
        context.getCounter(train ? SplitCounter.TRAIN_RECORDS : SplitCounter.TEST_RECORDS).increment(1);
    }

    @Override
    protected void cleanup(Context context) throws IOException, InterruptedException {
        mos.close();
    }
}
