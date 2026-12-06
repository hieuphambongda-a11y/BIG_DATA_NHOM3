package preprocessing;

import java.io.IOException;
import java.util.Random;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;

public class SplitMapper_Hung extends Mapper<LongWritable, Text, NullWritable, Text> {

    public static final String TRAIN_RATIO_KEY = "diabetes.split.train.ratio";
    public static final String SEED_KEY = "diabetes.split.seed";
    public static final double DEFAULT_TRAIN_RATIO = 0.8;
    public static final long DEFAULT_SEED = 42L;

    public enum SplitCounter {
        TOTAL_INPUT,
        EMPTY_SKIPPED,
        TRAIN_RECORDS,
        TEST_RECORDS
    }

    private MultipleOutputs<NullWritable, Text> multipleOutputs;
    private Random random;
    private double trainRatio;
    private final Text outLine = new Text();

    @Override
    protected void setup(Context context) throws IOException, InterruptedException {
        Configuration conf = context.getConfiguration();
        trainRatio = conf.getDouble(TRAIN_RATIO_KEY, DEFAULT_TRAIN_RATIO);
        if (trainRatio <= 0.0 || trainRatio >= 1.0) {
            trainRatio = DEFAULT_TRAIN_RATIO;
        }
        long seed = conf.getLong(SEED_KEY, DEFAULT_SEED);
        random = new Random(seed);
        multipleOutputs = new MultipleOutputs<>(context);
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        context.getCounter(SplitCounter.TOTAL_INPUT).increment(1);

        String line = value.toString().trim();
        if (line.isEmpty()) {
            context.getCounter(SplitCounter.EMPTY_SKIPPED).increment(1);
            return;
        }

        outLine.set(line);
        if (random.nextDouble() < trainRatio) {
            multipleOutputs.write("train", NullWritable.get(), outLine, "train/part");
            context.getCounter(SplitCounter.TRAIN_RECORDS).increment(1);
        } else {
            multipleOutputs.write("test", NullWritable.get(), outLine, "test/part");
            context.getCounter(SplitCounter.TEST_RECORDS).increment(1);
        }
    }

    @Override
    protected void cleanup(Context context) throws IOException, InterruptedException {
        if (multipleOutputs != null) {
            multipleOutputs.close();
        }
    }
}