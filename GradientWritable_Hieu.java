package com.diabetes.training;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

import org.apache.hadoop.io.Writable;

// Gói gradient của một hoặc nhiều dòng để truyền giữa Map, Combine, Reduce
public class GradientWritable implements Writable {

	public double[] grad;   // grad[0] là bias, grad[1..n] là các đặc trưng
	public double loss;     // tổng loss
	public long count;      // số dòng đã gộp

	public GradientWritable() {}   // Hadoop bắt buộc có constructor rỗng

	public GradientWritable(int size) { grad = new double[size]; }

	// Cộng gradient, loss, count của o vào chính nó
	public void add(GradientWritable o) {
		for (int i = 0; i < grad.length; i++) grad[i] += o.grad[i];
		loss += o.loss;
		count += o.count;
	}

	// Ghi ra byte: độ dài mảng, mảng, loss, count (thứ tự phải khớp readFields)
	@Override
	public void write(DataOutput out) throws IOException {
		out.writeInt(grad.length);
		for (double g : grad) out.writeDouble(g);
		out.writeDouble(loss);
		out.writeLong(count);
	}

	// Đọc lại đúng thứ tự đã ghi
	@Override
	public void readFields(DataInput in) throws IOException {
		grad = new double[in.readInt()];
		for (int i = 0; i < grad.length; i++) grad[i] = in.readDouble();
		loss = in.readDouble();
		count = in.readLong();
	}
}
