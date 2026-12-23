package preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class SplitMapper_Hung extends Mapper<LongWritable, Text, Text, Text> {

    public static final String TRAIN_RATIO_KEY = "diabetes.split.train.ratio";
    public static final String SEED_KEY = "diabetes.split.seed";
    public static final double DEFAULT_TRAIN_RATIO = 0.8;
    public static final long DEFAULT_SEED = 42L;

    public enum SplitCounter {
        TOTAL_INPUT,
        EMPTY_SKIPPED,
        INVALID_LABEL,
        EMITTED_RECORDS
    }

    private final Text outKey = new Text();
    private final Text outValue = new Text();

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        context.getCounter(SplitCounter.TOTAL_INPUT).increment(1);

        String line = value.toString().trim();
        if (line.isEmpty()) {
            context.getCounter(SplitCounter.EMPTY_SKIPPED).increment(1);
            return;
        }

        String[] parts = line.split(",", -1);
        String label = parts[0].trim();
        if (!"1".equals(label) && !"3".equals(label)) {
            context.getCounter(SplitCounter.INVALID_LABEL).increment(1);
            return;
        }

        outKey.set(label);
        outValue.set(line);
        context.write(outKey, outValue);
        context.getCounter(SplitCounter.EMITTED_RECORDS).increment(1);
    }
}
