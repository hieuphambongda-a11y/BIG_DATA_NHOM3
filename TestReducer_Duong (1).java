package com.diabetes.testing;

import java.io.IOException;
import java.util.Locale;

import org.apache.hadoop.io.DoubleWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;

/**
 * TestReducer_Duong: tổng hợp TP, TN, FP, FN (và tổng log-loss) từ tất cả Mapper,
 * sau đó tính các chỉ số đánh giá và ghi vào thư mục metrics/.
 *
 * Lưu ý: TestJob_Duong đặt số Reducer = 1 để mọi khóa đều về cùng một Reducer;
 * các chỉ số được tính trong cleanup() sau khi đã cộng đủ 5 khóa.
 */
public class TestReducer_Duong extends Reducer<Text, DoubleWritable, NullWritable, Text> {

    private MultipleOutputs<NullWritable, Text> mos;

    private double tp, tn, fp, fn, lossSum;

    @Override
    protected void setup(Context context) throws IOException, InterruptedException {
        mos = new MultipleOutputs<NullWritable, Text>(context);
    }

    @Override
    protected void reduce(Text key, Iterable<DoubleWritable> values, Context context)
            throws IOException, InterruptedException {
        double sum = 0.0;
        for (DoubleWritable v : values) {
            sum += v.get();
        }
        String k = key.toString();
        if (TestMapper_Duong.KEY_TP.equals(k)) {
            tp += sum;
        } else if (TestMapper_Duong.KEY_TN.equals(k)) {
            tn += sum;
        } else if (TestMapper_Duong.KEY_FP.equals(k)) {
            fp += sum;
        } else if (TestMapper_Duong.KEY_FN.equals(k)) {
            fn += sum;
        } else if (TestMapper_Duong.KEY_LOSS.equals(k)) {
            lossSum += sum;
        }
    }

    @Override
    protected void cleanup(Context context) throws IOException, InterruptedException {
        double total = tp + tn + fp + fn;

        double accuracy = safeDiv(tp + tn, total);
        double precision = safeDiv(tp, tp + fp);
        double recall = safeDiv(tp, tp + fn);          // Sensitivity
        double specificity = safeDiv(tn, tn + fp);
        double f1 = safeDiv(2.0 * precision * recall, precision + recall);
        double logLoss = safeDiv(lossSum, total);

        write("=== CONFUSION MATRIX (positive class = 1: diabetes) ===");
        write(String.format(Locale.US, "%-16s%-12s%-12s", "", "Pred_0", "Pred_1"));
        write(String.format(Locale.US, "%-16s%-12d%-12d", "Actual_0", (long) tn, (long) fp));
        write(String.format(Locale.US, "%-16s%-12d%-12d", "Actual_1", (long) fn, (long) tp));
        write("");
        write("=== METRICS ===");
        write("Total\t" + (long) total);
        write("TP\t" + (long) tp);
        write("TN\t" + (long) tn);
        write("FP\t" + (long) fp);
        write("FN\t" + (long) fn);
        write(String.format(Locale.US, "Accuracy\t%.4f", accuracy));
        write(String.format(Locale.US, "Precision\t%.4f", precision));
        write(String.format(Locale.US, "Recall\t%.4f", recall));
        write(String.format(Locale.US, "Specificity\t%.4f", specificity));
        write(String.format(Locale.US, "F1\t%.4f", f1));
        write(String.format(Locale.US, "LogLoss\t%.4f", logLoss));

        mos.close();
    }

    private void write(String line) throws IOException, InterruptedException {
        mos.write(TestJob_Duong.NAMED_METRICS, NullWritable.get(), new Text(line),
                TestJob_Duong.METRICS_BASE);
    }

    private static double safeDiv(double a, double b) {
        return b == 0.0 ? 0.0 : a / b;
    }
}
