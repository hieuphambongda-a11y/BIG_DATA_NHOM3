package com.diabetes.training;

import java.io.IOException;

import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;

// Mỗi dòng dữ liệu: tính gradient của riêng dòng đó (KHÔNG cập nhật w)
// Dữ liệu vào: Diabetes,x1..x7  (nhãn ở cột đầu, 1 = có bệnh, 3 = không)
public class LRMapper extends Mapper<LongWritable, Text, Text, GradientWritable> {

	public enum TrainCounter { TOTAL_RECORDS, INVALID_RECORDS }

	private static final Text KEY = new Text("g");   // mọi dòng dùng chung key để về cùng 1 Reducer

	private double[] w;   // w[0] là bias, w[1..n] là trọng số các đặc trưng

	// Chạy 1 lần khi Map task khởi động: đọc trọng số hiện tại từ cấu hình job
	@Override
	protected void setup(Context context) {
		String[] s = context.getConfiguration().get("weights").split(",");
		w = new double[s.length];
		for (int i = 0; i < s.length; i++) w[i] = Double.parseDouble(s[i]);
	}

	// Chạy 1 lần cho mỗi dòng dữ liệu
	@Override
	protected void map(LongWritable key, Text value, Context context)
			throws IOException, InterruptedException {

		String line = value.toString().trim();
		if (line.isEmpty()) return;

		String[] f = line.split(",");
		int n = w.length - 1;                      // số đặc trưng (7)
		if (f.length != n + 1) {                   // dòng sai định dạng
			context.getCounter(TrainCounter.INVALID_RECORDS).increment(1);
			return;
		}

		double[] x = new double[n];
		double y;
		try {
			// Nhãn ở cột đầu: 1 (có tiểu đường) -> 1, 3 (không) -> 0
			y = (Math.round(Double.parseDouble(f[0].trim())) == 1) ? 1.0 : 0.0;
			for (int i = 0; i < n; i++) x[i] = Double.parseDouble(f[i + 1].trim());
		} catch (NumberFormatException e) {
			context.getCounter(TrainCounter.INVALID_RECORDS).increment(1);
			return;
		}

		// 1. z = w0 + w1*x1 + ... + wn*xn
		double z = w[0];
		for (int i = 0; i < n; i++) z += w[i + 1] * x[i];

		// 2. p = sigmoid(z)
		double p = 1.0 / (1.0 + Math.exp(-z));

		// 3. gradient: (p - y) cho bias, (p - y) * xi cho các trọng số còn lại
		double err = p - y;
		GradientWritable g = new GradientWritable(w.length);
		g.grad[0] = err;
		for (int i = 0; i < n; i++) g.grad[i + 1] = err * x[i];

		// 4. loss (kẹp p để tránh ln(0)) và đếm 1 dòng
		double pc = Math.min(Math.max(p, 1e-10), 1 - 1e-10);
		g.loss = -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
		g.count = 1;

		context.getCounter(TrainCounter.TOTAL_RECORDS).increment(1);
		context.write(KEY, g);
	}
}
