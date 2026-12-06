package preprocessing;

import common.Constants;
import common.Constants.SplitCounter;
import java.io.IOException;
import java.util.Random;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class SplitMapper extends Mapper<LongWritable, Text, Text, Text> {
    private double trainRatio;
    private Random random;

    @Override
    protected void setup(Context context) {
        trainRatio = context.getConfiguration().getDouble(
                Constants.TRAIN_RATIO_KEY, Constants.DEFAULT_TRAIN_RATIO);
        long seed = Constants.DEFAULT_RANDOM_SEED
                + context.getTaskAttemptID().getTaskID().getId();
        random = new Random(seed);
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String line = value.toString().trim();
        if (line.isEmpty()) {
            return;
        }

        if (random.nextDouble() < trainRatio) {
            context.getCounter(SplitCounter.TRAIN_RECORDS).increment(1);
            context.write(new Text("train"), new Text(line));
        } else {
            context.getCounter(SplitCounter.TEST_RECORDS).increment(1);
            context.write(new Text("test"), new Text(line));
        }
    }
}