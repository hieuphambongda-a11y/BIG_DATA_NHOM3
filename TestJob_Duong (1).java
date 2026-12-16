package com.diabetes.testing;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.DoubleWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.LazyOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

/**
 * TestJob_Duong: cấu hình và chạy Job kiểm thử (dự đoán + đánh giá).
 *
 * Cách chạy độc lập:
 *   hadoop jar diabetes.jar com.diabetes.testing.TestJob_Duong \
 *       /diabetes/normalized/test /diabetes/model/final /diabetes/evaluation [threshold]
 *   (không truyền tham số thì dùng chính 3 đường dẫn mặc định trên)
 *
 * Kết quả ghi vào <outputDir>:
 *   predictions/part-m-xxxxx : actual,predicted,probability
 *   metrics/part-r-00000     : ma trận nhầm lẫn + Accuracy, Precision, Recall, Specificity, F1, LogLoss
 *
 * Gọi từ PipelineDriver:
 *   boolean ok = TestJob_Duong.runTest(conf,
 *           new Path("/diabetes/normalized/test"),
 *           new Path("/diabetes/model/final"),
 *           new Path("/diabetes/evaluation"));
 */
public class TestJob_Duong extends Configured implements Tool {

    /** Đường dẫn mặc định trên HDFS (khớp NormalizeJob_Nguyen và TrainingJob_Hieu). */
    public static final String DEFAULT_TEST_INPUT = "/diabetes/normalized/test";
    public static final String DEFAULT_MODEL_PATH = "/diabetes/model/final";
    public static final String DEFAULT_OUTPUT = "/diabetes/evaluation";

    public static final String NAMED_PREDICTIONS = "predictions";
    public static final String NAMED_METRICS = "metrics";

    /** Đường dẫn gốc (tương đối so với outputDir) của file do MultipleOutputs ghi. */
    public static final String PREDICTIONS_BASE = "predictions/part";
    public static final String METRICS_BASE = "metrics/part";

    /**
     * Chạy Job kiểm thử.
     *
     * @param testInput thư mục chứa tập test đã chuẩn hóa
     * @param modelPath file hoặc thư mục chứa mô hình cuối (w0..w7)
     * @param outputDir thư mục kết quả (sẽ bị XÓA nếu đã tồn tại)
     * @return true nếu Job thành công
     */
    public static boolean runTest(Configuration baseConf, Path testInput, Path modelPath,
            Path outputDir) throws IOException, InterruptedException, ClassNotFoundException {

        Configuration conf = new Configuration(baseConf);

        FileSystem fs = outputDir.getFileSystem(conf);
        if (fs.exists(outputDir)) {
            fs.delete(outputDir, true);
        }
        Path qualifiedModel = modelPath.getFileSystem(conf).makeQualified(modelPath);
        conf.set(TestMapper_Duong.CONF_MODEL_PATH, qualifiedModel.toString());

        Job job = Job.getInstance(conf, "Diabetes LR - Testing");
        job.setJarByClass(TestJob_Duong.class);

        job.setMapperClass(TestMapper_Duong.class);
        job.setReducerClass(TestReducer_Duong.class);
        job.setNumReduceTasks(1); // cần 1 Reducer để gom đủ TP/TN/FP/FN

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(DoubleWritable.class);
        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        job.setInputFormatClass(TextInputFormat.class);
        FileInputFormat.addInputPath(job, testInput);

        // Không tạo file part-r-xxxxx rỗng: toàn bộ kết quả đi qua MultipleOutputs
        LazyOutputFormat.setOutputFormatClass(job, TextOutputFormat.class);
        MultipleOutputs.addNamedOutput(job, NAMED_PREDICTIONS, TextOutputFormat.class,
                NullWritable.class, Text.class);
        MultipleOutputs.addNamedOutput(job, NAMED_METRICS, TextOutputFormat.class,
                NullWritable.class, Text.class);
        FileOutputFormat.setOutputPath(job, outputDir);

        boolean ok = job.waitForCompletion(true);
        if (ok) {
            Counters c = job.getCounters();
            System.out.println("Test records   : "
                    + c.findCounter(TestMapper_Duong.TestCounter.TOTAL_RECORDS).getValue());
            System.out.println("Invalid records: "
                    + c.findCounter(TestMapper_Duong.TestCounter.INVALID_RECORDS).getValue());
            printMetrics(conf, outputDir);
        }
        return ok;
    }

    /** In nội dung thư mục metrics/ ra console. */
    public static void printMetrics(Configuration conf, Path outputDir) throws IOException {
        Path metricsDir = new Path(outputDir, "metrics");
        FileSystem fs = metricsDir.getFileSystem(conf);
        if (!fs.exists(metricsDir)) {
            return;
        }
        for (FileStatus s : fs.listStatus(metricsDir)) {
            String name = s.getPath().getName();
            if (!s.isFile() || name.startsWith("_") || name.startsWith(".")) {
                continue;
            }
            BufferedReader br = new BufferedReader(
                    new InputStreamReader(fs.open(s.getPath()), StandardCharsets.UTF_8));
            try {
                String line;
                while ((line = br.readLine()) != null) {
                    System.out.println(line);
                }
            } finally {
                br.close();
            }
        }
    }

    @Override
    public int run(String[] args) throws Exception {
        // Không truyền tham số -> dùng đường dẫn mặc định của pipeline
        String testIn = DEFAULT_TEST_INPUT;
        String model = DEFAULT_MODEL_PATH;
        String out = DEFAULT_OUTPUT;
        if (args.length == 3 || args.length == 4) {
            testIn = args[0];
            model = args[1];
            out = args[2];
        } else if (args.length != 0) {
            System.err.println("Usage: TestJob_Duong [<testInputDir> <modelPath> <outputDir> [threshold]]");
            return 2;
        }
        Configuration conf = getConf();
        if (args.length == 4) {
            conf.setDouble(TestMapper_Duong.CONF_THRESHOLD, Double.parseDouble(args[3]));
        }
        boolean ok = runTest(conf, new Path(testIn), new Path(model), new Path(out));
        return ok ? 0 : 1;
    }

    public static void main(String[] args) throws Exception {
        System.exit(ToolRunner.run(new Configuration(), new TestJob_Duong(), args));
    }
}
