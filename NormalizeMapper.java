package com.diabetes.preprocessing;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

// z = (x - mean) / std, giu nguyen nhan o cot 0
public class NormalizeMapper extends Mapper<LongWritable, Text, NullWritable, Text> {

    private static final int TOTAL_COLUMNS = 8;
    public static final String STATS_PATH_CONF_KEY = "diabetes.stats.path";

    private final double[] means = new double[TOTAL_COLUMNS];
    private final double[] stds = new double[TOTAL_COLUMNS];

    @Override
    protected void setup(Context context) throws IOException, InterruptedException {
        Path statsDir = new Path(context.getConfiguration().get(STATS_PATH_CONF_KEY, "/diabetes/stats"));
        FileSystem fs = statsDir.getFileSystem(context.getConfiguration());

        int loaded = 0;
        for (FileStatus status : fs.listStatus(statsDir)) {
            if (!status.getPath().getName().startsWith("part-")) continue;
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(fs.open(status.getPath()), StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    String[] kv = line.trim().split("\t");
                    int col = Integer.parseInt(kv[0]);
                    String[] ms = kv[1].split(",");
                    means[col] = Double.parseDouble(ms[0]);
                    stds[col] = Double.parseDouble(ms[1]);
                    loaded++;
                }
            }
        }
        if (loaded != TOTAL_COLUMNS - 1) {
            throw new IOException("File thong ke thieu cot: " + loaded + "/7");
        }
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String[] parts = value.toString().trim().split(",");
        if (parts.length != TOTAL_COLUMNS) return;

        StringBuilder sb = new StringBuilder(parts[0]);
        for (int i = 1; i < TOTAL_COLUMNS; i++) {
            double val = Double.parseDouble(parts[i].trim());
            sb.append(',').append(stds[i] == 0.0 ? 0.0 : (val - means[i]) / stds[i]);
        }
        context.write(NullWritable.get(), new Text(sb.toString()));
    }
}
