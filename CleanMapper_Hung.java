package preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class CleanMapper_Hung extends Mapper<LongWritable, Text, NullWritable, Text> {

    public static final int TOTAL_COLUMNS = 8;

    public enum CleanCounter {
        TOTAL_READ,
        HEADER_SKIPPED,
        EMPTY_SKIPPED,
        INVALID_FORMAT,
        INVALID_VALUE,
        CLEAN_RECORDS
    }

    private final Text outValue = new Text();

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        context.getCounter(CleanCounter.TOTAL_READ).increment(1);

        String line = value.toString().trim();
        if (line.isEmpty()) {
            context.getCounter(CleanCounter.EMPTY_SKIPPED).increment(1);
            return;
        }

        if (isHeader(line)) {
            context.getCounter(CleanCounter.HEADER_SKIPPED).increment(1);
            return;
        }

        String[] parts = line.split(",", -1);
        if (parts.length != TOTAL_COLUMNS) {
            context.getCounter(CleanCounter.INVALID_FORMAT).increment(1);
            return;
        }

        double[] cols = new double[TOTAL_COLUMNS];
        for (int i = 0; i < TOTAL_COLUMNS; i++) {
            Double parsed = tryParseDouble(parts[i].trim());
            if (parsed == null) {
                context.getCounter(CleanCounter.INVALID_FORMAT).increment(1);
                return;
            }
            cols[i] = parsed;
        }

        if (!isValidRow(cols)) {
            context.getCounter(CleanCounter.INVALID_VALUE).increment(1);
            return;
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < TOTAL_COLUMNS; i++) {
            if (i > 0) {
                sb.append(",");
            }
            sb.append(formatCol(i, parts[i].trim(), cols[i]));
        }

        outValue.set(sb.toString());
        context.write(NullWritable.get(), outValue);
        context.getCounter(CleanCounter.CLEAN_RECORDS).increment(1);
    }

    private boolean isHeader(String line) {
        String lower = line.toLowerCase();
        return lower.startsWith("diabetes,bmi,") && lower.contains("difficulty_walking");
    }

    private Double tryParseDouble(String s) {
        if (s == null || s.isEmpty()) {
            return null;
        }
        try {
            double val = Double.parseDouble(s);
            if (Double.isNaN(val) || Double.isInfinite(val)) {
                return null;
            }
            return val;
        } catch (NumberFormatException e) {
            return null;
        }
    }

    private boolean isIntValue(double val, int min, int max) {
        long rounded = Math.round(val);
        return Math.abs(val - rounded) < 1e-9 && rounded >= min && rounded <= max;
    }

    private boolean isValidRow(double[] c) {
        long diabetes = Math.round(c[0]);
        boolean validDiabetes = Math.abs(c[0] - diabetes) < 1e-9 && (diabetes == 1 || diabetes == 3);
        if (!validDiabetes) return false;

        if (c[1] <= 0.0) return false;

        if (!isIntValue(c[2], 1, 2)) return false;

        if (!isIntValue(c[3], 1, 2)) return false;

        if (!isIntValue(c[4], 1, 13)) return false;

        if (!isIntValue(c[5], 1, 2)) return false;

        if (!isIntValue(c[6], 1, 5)) return false;

        if (!isIntValue(c[7], 1, 2)) return false;

        return true;
    }

    private String formatCol(int index, String raw, double val) {
        if (index == 1) {
            return raw;
        }
        return String.valueOf(Math.round(val));
    }
}