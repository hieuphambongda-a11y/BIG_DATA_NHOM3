package com.diabetes.training;

import java.io.IOException;

import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Reducer;

// Cộng gộp gradient ngay trên máy Map để giảm dữ liệu truyền đi (chỉ cộng, không chia)
public class LRCombiner extends Reducer<Text, GradientWritable, Text, GradientWritable> {

	private int size;   // số trọng số = số đặc trưng + 1

	@Override
	protected void setup(Context context) {
		size = context.getConfiguration().get("weights").split(",").length;
	}

	@Override
	protected void reduce(Text key, Iterable<GradientWritable> values, Context context)
			throws IOException, InterruptedException {

		GradientWritable sum = new GradientWritable(size);
		for (GradientWritable v : values) sum.add(v);   // cộng dồn ngay, không giữ tham chiếu
		context.write(key, sum);
	}
}
