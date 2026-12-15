package preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

public class StatsReducer_Nguyen extends Reducer<IntWritable, Text, IntWritable, Text> {

    private final Text outStats = new Text();

    @Override
    protected void reduce(IntWritable key, Iterable<Text> values, Context context)
            throws IOException, InterruptedException {
        long totalCount = 0;
        double totalSum = 0.0;
        double totalSumSq = 0.0;

        for (Text val : values) {
            String[] tokens = val.toString().split(",");
            if (tokens.length == 3) {
                totalCount += Long.parseLong(tokens[0]);
                totalSum += Double.parseDouble(tokens[1]);
                totalSumSq += Double.parseDouble(tokens[2]);
            }
        }

        if (totalCount > 0) {
            double mean = totalSum / totalCount;
            double variance = (totalSumSq / totalCount) - (mean * mean);
            double std = Math.sqrt(Math.max(0.0, variance));

            outStats.set(mean + "," + std);
            context.write(key, outStats);
        }
    }
}
