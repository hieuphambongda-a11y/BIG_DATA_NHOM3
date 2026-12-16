package com.diabetes.training;

import java.io.IOException;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

// Cộng toàn bộ gradient rồi cập nhật trọng số MỘT lần (Batch Gradient Descent)
public class LRReducer extends Reducer<Text, GradientWritable, NullWritable, Text> {

	private double[] w;    // trọng số cũ
	private double lr;     // learning rate

	@Override
	protected void setup(Context context) {
		Configuration conf = context.getConfiguration();
		String[] s = conf.get("weights").split(",");
		w = new double[s.length];
		for (int i = 0; i < s.length; i++) w[i] = Double.parseDouble(s[i]);
		lr = conf.getDouble("learningRate", TrainingJob.DEFAULT_LEARNING_RATE);
	}

	@Override
	protected void reduce(Text key, Iterable<GradientWritable> values, Context context)
			throws IOException, InterruptedException {

		// 1. Cộng gradient của mọi dòng
		GradientWritable sum = new GradientWritable(w.length);
		for (GradientWritable v : values) sum.add(v);
		if (sum.count == 0) throw new IOException("Khong co dong du lieu hop le nao de huan luyen");

		// 2. Cập nhật: w = w - lr * (gradient trung bình)
		StringBuilder newW = new StringBuilder();
		for (int i = 0; i < w.length; i++) {
			if (i > 0) newW.append(",");
			newW.append(w[i] - lr * sum.grad[i] / sum.count);
		}

		// 3. Ghi 1 dòng: "loss w0,w1,...,wn" (loss của w CŨ, tính trước khi cập nhật)
		context.write(NullWritable.get(), new Text(sum.loss / sum.count + " " + newW));
	}
}
