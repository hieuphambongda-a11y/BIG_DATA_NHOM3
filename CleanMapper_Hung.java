package preprocessing;

import common.Constants;
import common.Constants.CleanCounter;
import common.Utils;
import java.io.IOException;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class CleanMapper extends Mapper<LongWritable, Text, NullWritable, Text> {

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        context.getCounter(CleanCounter.TOTAL_LINES).increment(1);

        String rawLine = value.toString().trim();
        if (rawLine.isEmpty()) {
            context.getCounter(CleanCounter.EMPTY_LINE).increment(1);
            return;
        }

        if (Utils.isHeader(rawLine)) {
            context.getCounter(CleanCounter.HEADER_SKIPPED).increment(1);
            return;
        }

        String[] tokens = Utils.splitCsv(rawLine);
        if (tokens.length != Constants.TOTAL_COLUMNS) {
            context.getCounter(CleanCounter.BAD_COLUMN_COUNT).increment(1);
            return;
        }

        double[] features = new double[Constants.NUM_FEATURES];
        int featureIdx = 0;

        for (int i = 0; i < tokens.length; i++) {
            if (i == Constants.LABEL_INDEX) {
                continue;
            }
            Double parsed = Utils.tryParseDouble(tokens[i]);
            if (parsed == null) {
                context.getCounter(CleanCounter.NON_NUMERIC_VALUE).increment(1);
                return;
            }
            features[featureIdx++] = parsed;
        }

        Double outcomeVal = Utils.tryParseDouble(tokens[Constants.LABEL_INDEX]);
        if (outcomeVal == null) {
            context.getCounter(CleanCounter.NON_NUMERIC_VALUE).increment(1);
            return;
        }

        if (outcomeVal != 0.0 && outcomeVal != 1.0) {
            context.getCounter(CleanCounter.INVALID_VALUE).increment(1);
            return;
        }

        // Kiểm tra giá trị bất thường/thiếu của các cột cốt lõi trong diabetes.csv
        if (features[0] < 0
                || features[1] <= 0
                || features[2] <= 0
                || features[5] <= 0
                || features[6] <= 0
                || features[7] < 18) {
            context.getCounter(CleanCounter.INVALID_VALUE).increment(1);
            return;
        }

        StringBuilder sb = new StringBuilder();
        for (double f : features) {
            sb.append(f).append(",");
        }
        sb.append(outcomeVal.intValue());

        context.getCounter(CleanCounter.CLEAN_RECORDS).increment(1);
        context.write(NullWritable.get(), new Text(sb.toString()));
    }
}