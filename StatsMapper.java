package com.diabetes.preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

// key = chi so cot 1..7, value = "1,x,x*x"
public class StatsMapper extends Mapper<LongWritable, Text, IntWritable, Text> {

    private static final int TOTAL_COLUMNS = 8;
    private final IntWritable colKey = new IntWritable();
    private final Text statsVal = new Text();

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String[] parts = value.toString().trim().split(",");
        if (parts.length != TOTAL_COLUMNS) return;

        for (int i = 1; i < TOTAL_COLUMNS; i++) {
            double val = Double.parseDouble(parts[i].trim());
            colKey.set(i);
            statsVal.set("1," + val + "," + (val * val));
            context.write(colKey, statsVal);
        }
    }
}
