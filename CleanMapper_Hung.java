package preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class CleanMapper_Hung extends Mapper<LongWritable, Text, NullWritable, Text> {

    public static final int NUM_FEATURES = 8;
    public static final int LABEL_INDEX = 8;
    public static final int TOTAL_COLUMNS = 9;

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

        double[] features = new double[NUM_FEATURES];
        for (int i = 0; i < NUM_FEATURES; i++) {
            Double parsed = tryParseDouble(parts[i].trim());
            if (parsed == null) {
                context.getCounter(CleanCounter.INVALID_FORMAT).increment(1);
                return;
            }
            features[i] = parsed;
        }

        Double labelVal = tryParseDouble(parts[LABEL_INDEX].trim());
        if (labelVal == null) {
            context.getCounter(CleanCounter.INVALID_FORMAT).increment(1);
            return;
        }

        int label = (int) Math.round(labelVal);
        if (Math.abs(labelVal - label) > 1e-9 || (label != 0 && label != 1)) {
            context.getCounter(CleanCounter.INVALID_VALUE).increment(1);
            return;
        }

        if (!isValidFeatures(features)) {
            context.getCounter(CleanCounter.INVALID_VALUE).increment(1);
            return;
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < NUM_FEATURES; i++) {
            sb.append(formatNumber(parts[i].trim(), features[i])).append(",");
        }
        sb.append(label);

        outValue.set(sb.toString());
        context.write(NullWritable.get(), outValue);
        context.getCounter(CleanCounter.CLEAN_RECORDS).increment(1);
    }

    private boolean isHeader(String line) {
        String lower = line.toLowerCase();
        return lower.startsWith("pregnancies,") && lower.contains("outcome");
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

    private boolean isValidFeatures(double[] f) {
        if (f[0] < 0) return false;
        if (f[1] <= 0) return false;
        if (f[2] <= 0) return false;
        if (f[5] <= 0) return false;
        if (f[6] <= 0) return false;
        if (f[7] < 18) return false;
        return true;
    }

    private String formatNumber(String raw, double val) {
        if (Math.abs(val - Math.rint(val)) < 1e-9 && !raw.contains(".")) {
            return String.valueOf((long) Math.rint(val));
        }
        return raw;
    }
}