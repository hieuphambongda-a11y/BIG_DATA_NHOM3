package preprocessing;

import java.io.IOException;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

public class StatsMapper_Nguyen extends Mapper<LongWritable, Text, IntWritable, Text> {

    private static final int TOTAL_COLUMNS = 8;
    private final IntWritable colKey = new IntWritable();
    private final Text statsVal = new Text();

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

        // Bỏ qua index 0 (cột nhãn diabetes), chỉ tính thống kê cho 7 đặc trưng từ index 1 đến 7
        for (int i = 1; i < TOTAL_COLUMNS; i++) {
            try {
                double val = Double.parseDouble(parts[i].trim());
                colKey.set(i);
                statsVal.set("1," + val + "," + (val * val));
                context.write(colKey, statsVal);
            } catch (NumberFormatException e) {
                // Bỏ qua nếu gặp dòng lỗi định dạng
            }
        }
    }
}