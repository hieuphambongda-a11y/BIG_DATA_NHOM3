package com.diabetes.preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

// Bo header, dong trong, dong sai; giu 8 cot
public class CleanMapper extends Mapper<LongWritable, Text, NullWritable, Text> {

    private static final int TOTAL_COLUMNS = 8;
    // Mien gia tri cot 2..7 (cot 0 la nhan, cot 1 la BMI)
    private static final int[] MIN = {0, 0, 1, 1, 1, 1, 1, 1};
    private static final int[] MAX = {0, 0, 2, 2, 13, 2, 5, 2};

    public enum CleanCounter {
        TOTAL_READ, HEADER_SKIPPED, EMPTY_SKIPPED, INVALID_FORMAT, INVALID_VALUE, CLEAN_RECORDS
    }

    private final Text outValue = new Text();

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        context.getCounter(CleanCounter.TOTAL_READ).increment(1);

        String line = value.toString().replace("\uFEFF", "").trim();
        if (line.isEmpty()) {
            context.getCounter(CleanCounter.EMPTY_SKIPPED).increment(1);
            return;
        }
        if (line.toLowerCase().startsWith("diabetes,")) {
            context.getCounter(CleanCounter.HEADER_SKIPPED).increment(1);
            return;
        }

        String[] parts = line.split(",", -1);
        if (parts.length != TOTAL_COLUMNS) {
            context.getCounter(CleanCounter.INVALID_FORMAT).increment(1);
            return;
        }

        double[] c = new double[TOTAL_COLUMNS];
        try {
            for (int i = 0; i < TOTAL_COLUMNS; i++) {
                parts[i] = parts[i].trim();
                c[i] = Double.parseDouble(parts[i]);
                if (Double.isNaN(c[i]) || Double.isInfinite(c[i])) throw new NumberFormatException();
            }
        } catch (NumberFormatException e) {
            context.getCounter(CleanCounter.INVALID_FORMAT).increment(1);
            return;
        }

        if (!isValidRow(c)) {
            context.getCounter(CleanCounter.INVALID_VALUE).increment(1);
            return;
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < TOTAL_COLUMNS; i++) {
            if (i > 0) sb.append(',');
            if (i == 1) sb.append(parts[i]);
            else sb.append(Math.round(c[i]));
        }
        outValue.set(sb.toString());
        context.write(NullWritable.get(), outValue);
        context.getCounter(CleanCounter.CLEAN_RECORDS).increment(1);
    }

    private boolean isValidRow(double[] c) {
        if (c[0] != 1 && c[0] != 3) return false;
        if (c[1] <= 0) return false;
        for (int i = 2; i < TOTAL_COLUMNS; i++) {
            if (c[i] != Math.floor(c[i]) || c[i] < MIN[i] || c[i] > MAX[i]) return false;
        }
        return true;
    }
}
