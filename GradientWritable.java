package com.diabetes.training;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import org.apache.hadoop.io.Writable;

// Gradient cua mot hoac nhieu dong, truyen giua Map, Combine, Reduce
public class GradientWritable implements Writable {

    public double[] grad;   // grad[0] la bias
    public double loss;
    public long count;

    public GradientWritable() {}

    public GradientWritable(int size) { grad = new double[size]; }

    public void add(GradientWritable o) {
        for (int i = 0; i < grad.length; i++) grad[i] += o.grad[i];
        loss += o.loss;
        count += o.count;
    }

    @Override
    public void write(DataOutput out) throws IOException {
        out.writeInt(grad.length);
        for (double g : grad) out.writeDouble(g);
        out.writeDouble(loss);
        out.writeLong(count);
    }

    @Override
    public void readFields(DataInput in) throws IOException {
        grad = new double[in.readInt()];
        for (int i = 0; i < grad.length; i++) grad[i] = in.readDouble();
        loss = in.readDouble();
        count = in.readLong();
    }
}
