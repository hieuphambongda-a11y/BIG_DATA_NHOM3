package com.diabetes.testing;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.DoubleWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;

/**
 * TestMapper_Duong: đọc mô hình cuối cùng, dự đoán nhãn cho từng bản ghi kiểm thử.
 *
 * Đầu vào  (đầu ra của NormalizeJob_Nguyen): label,x1,...,x7
 *            label gốc: 1 = có tiểu đường (lớp dương), 3 = không; x1..x7 đã chuẩn hóa Z-score.
 * Mô hình  : file final/weights.txt do TrainingJob_Hieu ghi: "w0,w1,...,w7" (w0 = bias).
 *
 * Đầu ra:
 *  - Ghi từng dự đoán "actual,predicted,probability" (actual/predicted: 1 = có bệnh, 0 = không)
 *    vào thư mục predictions/ (qua MultipleOutputs).
 *  - Gộp cục bộ (in-mapper combining) TP, TN, FP, FN và tổng log-loss rồi
 *    emit 5 cặp (key, value) trong cleanup() để TestReducer_Duong tổng hợp.
 */
public class TestMapper_Duong extends Mapper<LongWritable, Text, Text, DoubleWritable> {

    /** Các khóa cấu hình (được TestJob_Duong set). */
    public static final String CONF_MODEL_PATH = "diabetes.test.model.path";
    public static final String CONF_THRESHOLD = "diabetes.test.threshold";
    public static final String CONF_NUM_FEATURES = "diabetes.test.num.features";
    /** true nếu nhãn nằm ở cột ĐẦU TIÊN (mặc định true, khớp đầu ra của NormalizeJob). */
    public static final String CONF_LABEL_FIRST = "diabetes.test.label.first";

    public static final int DEFAULT_NUM_FEATURES = 7;
    public static final double DEFAULT_THRESHOLD = 0.5;

    /** Các khóa trung gian gửi sang Reducer. */
    public static final String KEY_TP = "TP";
    public static final String KEY_TN = "TN";
    public static final String KEY_FP = "FP";
    public static final String KEY_FN = "FN";
    public static final String KEY_LOSS = "LOSS";

    /** Hadoop Counters để thống kê bản ghi. */
    public enum TestCounter {
        TOTAL_RECORDS, INVALID_RECORDS
    }

    private static final double EPS = 1e-15;

    private double[] weights;
    private int numFeatures;
    private double threshold;
    private boolean labelFirst;
    private MultipleOutputs<Text, DoubleWritable> mos;

    private long tp, tn, fp, fn;
    private double lossSum;

    @Override
    protected void setup(Context context) throws IOException, InterruptedException {
        Configuration conf = context.getConfiguration();
        numFeatures = conf.getInt(CONF_NUM_FEATURES, DEFAULT_NUM_FEATURES);
        threshold = conf.getDouble(CONF_THRESHOLD, DEFAULT_THRESHOLD);
        labelFirst = conf.getBoolean(CONF_LABEL_FIRST, true);

        String modelPath = conf.get(CONF_MODEL_PATH);
        if (modelPath == null || modelPath.isEmpty()) {
            throw new IOException("Thieu cau hinh " + CONF_MODEL_PATH);
        }
        weights = loadWeights(conf, new Path(modelPath), numFeatures + 1);
        mos = new MultipleOutputs<Text, DoubleWritable>(context);
    }

    @Override
    protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {

        String line = value.toString().trim();
        if (line.isEmpty()) {
            return;
        }

        String[] f = line.split(",");
        if (f.length != numFeatures + 1) {
            context.getCounter(TestCounter.INVALID_RECORDS).increment(1);
            return;
        }

        double[] x = new double[numFeatures];
        double yRaw;
        int offset = labelFirst ? 1 : 0;              // vị trí cột đặc trưng đầu tiên
        int labelIdx = labelFirst ? 0 : numFeatures;  // vị trí cột nhãn
        try {
            for (int j = 0; j < numFeatures; j++) {
                x[j] = Double.parseDouble(f[offset + j].trim());
            }
            yRaw = Double.parseDouble(f[labelIdx].trim());
        } catch (NumberFormatException e) {
            // Dòng header hoặc dòng sai định dạng
            context.getCounter(TestCounter.INVALID_RECORDS).increment(1);
            return;
        }
        // Nhãn gốc: 1 = có tiểu đường -> 1 ; 3 = không -> 0 (giống LRMapper của Training).
        // Chấp nhận thêm 0 -> 0 phòng khi nhóm đổi sang nhãn 0/1.
        long lab = Math.round(yRaw);
        int actual;
        if (lab == 1) {
            actual = 1;
        } else if (lab == 3 || lab == 0) {
            actual = 0;
        } else {
            context.getCounter(TestCounter.INVALID_RECORDS).increment(1);
            return;
        }

        // z = w0 + w1*x1 + ... + wd*xd ; p = sigmoid(z)
        double z = weights[0];
        for (int j = 0; j < numFeatures; j++) {
            z += weights[j + 1] * x[j];
        }
        double p = sigmoid(z);
        int predicted = (p > threshold) ? 1 : 0;

        // Ma trận nhầm lẫn (lớp dương = 1 = có bệnh tiểu đường)
        if (actual == 1 && predicted == 1) {
            tp++;
        } else if (actual == 0 && predicted == 0) {
            tn++;
        } else if (actual == 0 && predicted == 1) {
            fp++;
        } else {
            fn++;
        }

        // Log-loss (cross-entropy) của bản ghi
        double pc = Math.min(Math.max(p, EPS), 1.0 - EPS);
        lossSum += -(actual * Math.log(pc) + (1 - actual) * Math.log(1.0 - pc));

        context.getCounter(TestCounter.TOTAL_RECORDS).increment(1);

        // Ghi dự đoán chi tiết: actual,predicted,probability
        String out = String.format(Locale.US, "%d,%d,%.6f", actual, predicted, p);
        mos.write(TestJob_Duong.NAMED_PREDICTIONS, NullWritable.get(), new Text(out),
                TestJob_Duong.PREDICTIONS_BASE);
    }

    @Override
    protected void cleanup(Context context) throws IOException, InterruptedException {
        // In-mapper combining: mỗi Mapper chỉ gửi 5 cặp (key, value)
        context.write(new Text(KEY_TP), new DoubleWritable(tp));
        context.write(new Text(KEY_TN), new DoubleWritable(tn));
        context.write(new Text(KEY_FP), new DoubleWritable(fp));
        context.write(new Text(KEY_FN), new DoubleWritable(fn));
        context.write(new Text(KEY_LOSS), new DoubleWritable(lossSum));
        mos.close();
    }

    // ------------------------------------------------------------------
    // Hàm tiện ích
    // ------------------------------------------------------------------

    /** Sigmoid ổn định số học (tránh tràn exp). */
    static double sigmoid(double z) {
        if (z >= 0) {
            return 1.0 / (1.0 + Math.exp(-z));
        }
        double e = Math.exp(z);
        return e / (1.0 + e);
    }

    /**
     * Đọc trọng số mô hình từ một file hoặc một thư mục (bỏ qua file bắt đầu
     * bằng '_' hoặc '.').
     *
     * Các định dạng được chấp nhận:
     *  A) 1 dòng:            w0,w1,...,w7   (có thể có nhãn đứng trước, vd "weights\t0.1,0.2,...")
     *  B) mỗi dòng 1 số:     w0 \n w1 \n ... \n w7
     *  C) mỗi dòng "i,wi":   0,0.12 \n 1,-0.5 \n ...
     */
    static double[] loadWeights(Configuration conf, Path modelPath, int expectedLen)
            throws IOException {

        FileSystem fs = modelPath.getFileSystem(conf);
        FileStatus st = fs.getFileStatus(modelPath);

        List<Path> files = new ArrayList<Path>();
        if (st.isDirectory()) {
            FileStatus[] list = fs.listStatus(modelPath);
            Arrays.sort(list, new Comparator<FileStatus>() {
                @Override
                public int compare(FileStatus a, FileStatus b) {
                    return a.getPath().getName().compareTo(b.getPath().getName());
                }
            });
            for (FileStatus s : list) {
                String name = s.getPath().getName();
                if (s.isFile() && !name.startsWith("_") && !name.startsWith(".")) {
                    files.add(s.getPath());
                }
            }
        } else {
            files.add(modelPath);
        }

        List<double[]> rows = new ArrayList<double[]>();
        for (Path p : files) {
            BufferedReader br = new BufferedReader(
                    new InputStreamReader(fs.open(p), StandardCharsets.UTF_8));
            try {
                String line;
                while ((line = br.readLine()) != null) {
                    line = line.trim();
                    if (line.isEmpty()) {
                        continue;
                    }
                    double[] nums = extractNumbers(line);
                    if (nums.length > 0) {
                        rows.add(nums);
                    }
                }
            } finally {
                br.close();
            }
        }

        if (rows.isEmpty()) {
            throw new IOException("Khong doc duoc trong so nao tu mo hinh: " + modelPath);
        }

        double[] w;
        if (rows.size() == 1) {
            // Định dạng A
            w = rows.get(0);
        } else {
            boolean allOne = true;
            boolean allTwo = true;
            for (double[] r : rows) {
                allOne &= (r.length == 1);
                allTwo &= (r.length == 2);
            }
            if (allOne) {
                // Định dạng B
                w = new double[rows.size()];
                for (int i = 0; i < w.length; i++) {
                    w[i] = rows.get(i)[0];
                }
            } else if (allTwo && rows.size() == expectedLen) {
                // Định dạng C: "chỉ số, giá trị"
                w = new double[expectedLen];
                boolean[] seen = new boolean[expectedLen];
                for (double[] r : rows) {
                    int idx = (int) r[0];
                    if (idx != r[0] || idx < 0 || idx >= expectedLen || seen[idx]) {
                        throw new IOException("Chi so trong so khong hop le: " + r[0]);
                    }
                    seen[idx] = true;
                    w[idx] = r[1];
                }
            } else {
                throw new IOException("Dinh dang file mo hinh khong nhan dang duoc: " + modelPath);
            }
        }

        if (w.length != expectedLen) {
            throw new IOException("Mo hinh co " + w.length + " trong so, can " + expectedLen
                    + " (bias + " + (expectedLen - 1) + " dac trung)");
        }
        for (double v : w) {
            if (Double.isNaN(v) || Double.isInfinite(v)) {
                throw new IOException("Mo hinh chua gia tri NaN/Infinity");
            }
        }
        return w;
    }

    /** Lấy mọi token là số trong một dòng (tách theo dấu phẩy, chấm phẩy, khoảng trắng, tab). */
    private static double[] extractNumbers(String line) {
        String[] tokens = line.split("[,;\\s]+");
        List<Double> out = new ArrayList<Double>();
        for (String t : tokens) {
            if (t.isEmpty()) {
                continue;
            }
            try {
                out.add(Double.valueOf(t));
            } catch (NumberFormatException e) {
                // bỏ qua token chữ (nhãn)
            }
        }
        double[] arr = new double[out.size()];
        for (int i = 0; i < arr.length; i++) {
            arr[i] = out.get(i);
        }
        return arr;
    }
}
