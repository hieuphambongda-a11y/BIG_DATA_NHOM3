package preprocessing;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class NormalizeMapper_Nguyen extends Mapper<LongWritable, Text, NullWritable, Text> {

    private static final int TOTAL_COLUMNS = 8;
    public static final String STATS_PATH_CONF_KEY = "diabetes.stats.path";

    private final double[] means = new double[TOTAL_COLUMNS];
    private final double[] stds = new double[TOTAL_COLUMNS];
    private final Text outNormalized = new Text();

    @Override
    protected void setup(Context context) throws IOException, InterruptedException {
        Configuration conf = context.getConfiguration();
        String statsDirStr = conf.get(STATS_PATH_CONF_KEY, "/diabetes/stats");
        Path statsDir = new Path(statsDirStr);
        FileSystem fs = FileSystem.get(conf);

        if (!fs.exists(statsDir)) {
            throw new IOException("Không tìm thấy thư mục thống kê tại: " + statsDirStr);
        }

        for (FileStatus status : fs.listStatus(statsDir)) {
            String fileName = status.getPath().getName();
            if (status.isFile() && fileName.startsWith("part-")) {
                try (BufferedReader reader = new BufferedReader(
                        new InputStreamReader(fs.open(status.getPath()), StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        line = line.trim();
                        if (line.isEmpty()) continue;

                        String[] kv = line.split("\\t");
                        if (kv.length == 2) {
                            int colIdx = Integer.parseInt(kv[0].trim());
                            String[] ms = kv[1].split(",");
                            if (colIdx >= 1 && colIdx < TOTAL_COLUMNS && ms.length == 2) {
                                means[colIdx] = Double.parseDouble(ms[0].trim());
                                stds[colIdx] = Double.parseDouble(ms[1].trim());
                            }
                        }
                    }
                }
            }
        }
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {
        String line = value.toString().trim();
        if (line.isEmpty()) {
            return;
        }

        String[] parts = line.split(",");
        if (parts.length != TOTAL_COLUMNS) {
            return;
        }

        StringBuilder sb = new StringBuilder();
        // Giữ nguyên cột index 0 là nhãn (diabetes: 1 hoặc 3)
        sb.append(parts[0].trim());

        // Chuẩn hóa Z-score cho 7 cột đặc trưng từ index 1 đến 7
        for (int i = 1; i < TOTAL_COLUMNS; i++) {
            double val = Double.parseDouble(parts[i].trim());
            double normVal = (stds[i] == 0.0) ? 0.0 : (val - means[i]) / stds[i];
            sb.append(",").append(normVal);
        }

        outNormalized.set(sb.toString());
        context.write(NullWritable.get(), outNormalized);
    }
}