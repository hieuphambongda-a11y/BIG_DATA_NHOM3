package common;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import org.apache.hadoop.io.Writable;

public class GradientWritable implements Writable {
    private double[] gradient;
    private double loss;
    private long count;

    public GradientWritable() {
        this.gradient = new double[0];
        this.loss = 0.0;
        this.count = 0L;
    }

    public GradientWritable(double[] gradient, double loss, long count) {
        this.gradient = gradient != null ? gradient : new double[0];
        this.loss = loss;
        this.count = count;
    }

    public double[] getGradient() {
        return gradient;
    }

    public void setGradient(double[] gradient) {
        this.gradient = gradient;
    }

    public double getLoss() {
        return loss;
    }

    public void setLoss(double loss) {
        this.loss = loss;
    }

    public long getCount() {
        return count;
    }

    public void setCount(long count) {
        this.count = count;
    }

    @Override
    public void write(DataOutput out) throws IOException {
        out.writeInt(gradient.length);
        for (double g : gradient) {
            out.writeDouble(g);
        }
        out.writeDouble(loss);
        out.writeLong(count);
    }

    @Override
    public void readFields(DataInput in) throws IOException {
        int len = in.readInt();
        this.gradient = new double[len];
        for (int i = 0; i < len; i++) {
            this.gradient[i] = in.readDouble();
        }
        this.loss = in.readDouble();
        this.count = in.readLong();
    }
}