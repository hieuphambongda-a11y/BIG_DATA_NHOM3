package com.diabetes.training;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.FSDataOutputStream;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.TaskCounter;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

/**
 * Vòng lặp epoch: mỗi epoch là một job MapReduce (API mới), trọng số mới là đầu vào của epoch sau.
 *
 * Chạy:
 *   hadoop jar diabetes.jar com.diabetes.training.TrainingJob \
 *       -Dinput=/diabetes/normalized/train -Doutput=/diabetes/model \
 *       [-Depochs=50] [-DlearningRate=1.0] [-DnumFeatures=7]
 *
 * Kết quả: <output>/epoch-e/part-r-00000 và <output>/final/weights.txt.
 * Toàn bộ thư mục <output> cũ bị XÓA trước khi chạy để các epoch không đụng nhau.
 */
public class TrainingJob extends Configured implements Tool {

	public static final double DEFAULT_LEARNING_RATE = 1.0;

	/**
	 * Huấn luyện và trả về chuỗi trọng số cuối "w0,w1,...,wn" (null nếu một epoch thất bại).
	 */
	public static String runTraining(Configuration baseConf, Path input, Path output,
			int epochs, int numFeatures, double learningRate)
			throws IOException, InterruptedException, ClassNotFoundException {

		FileSystem fs = output.getFileSystem(baseConf);
		if (fs.exists(output)) {
			fs.delete(output, true);   // xóa kết quả cũ (mọi epoch-* và final)
		}

		// Trọng số ban đầu = 0 (bias + numFeatures trọng số): "0,0,...,0"
		StringBuilder init = new StringBuilder("0");
		for (int i = 0; i < numFeatures; i++) init.append(",0");
		String weights = init.toString();

		for (int e = 1; e <= epochs; e++) {
			Path outDir = new Path(output, "epoch-" + e);

			Configuration conf = new Configuration(baseConf);
			conf.set("weights", weights);                      // đưa trọng số hiện tại cho Map, Combine, Reduce
			conf.setDouble("learningRate", learningRate);

			Job job = Job.getInstance(conf, "LR epoch " + e);
			job.setJarByClass(TrainingJob.class);

			job.setMapperClass(LRMapper.class);
			job.setCombinerClass(LRCombiner.class);
			job.setReducerClass(LRReducer.class);
			job.setNumReduceTasks(1);                          // 1 Reducer để ra 1 bộ trọng số

			job.setMapOutputKeyClass(Text.class);
			job.setMapOutputValueClass(GradientWritable.class);
			job.setOutputKeyClass(NullWritable.class);
			job.setOutputValueClass(Text.class);

			FileInputFormat.addInputPath(job, input);
			FileOutputFormat.setOutputPath(job, outDir);

			if (!job.waitForCompletion(false)) {
				System.err.println("Epoch " + e + " that bai");
				return null;
			}

			// Đọc "loss w0,w1,...,wn" của epoch vừa xong
			String line = readFirstLine(fs, new Path(outDir, "part-r-00000"));
			String[] parts = line.split(" ");

			Counters c = job.getCounters();
			System.out.println("Epoch " + e + " - Loss = " + parts[0]
					+ " | Map tasks = " + c.findCounter(JobCounterName.LAUNCHED_MAPS).getValue()
					+ " | Combine in/out = "
					+ c.findCounter(TaskCounter.COMBINE_INPUT_RECORDS).getValue() + "/"
					+ c.findCounter(TaskCounter.COMBINE_OUTPUT_RECORDS).getValue());
			weights = parts[1];                                // trọng số mới cho epoch sau
		}

		System.out.println("Trong so cuoi: " + weights);

		// Lưu trọng số cuối để bước Testing dùng
		FSDataOutputStream out = fs.create(new Path(output, "final/weights.txt"), true);
		out.write((weights + "\n").getBytes(StandardCharsets.UTF_8));
		out.close();
		return weights;
	}

	private static String readFirstLine(FileSystem fs, Path p) throws IOException {
		BufferedReader br = new BufferedReader(new InputStreamReader(fs.open(p), StandardCharsets.UTF_8));
		try {
			String line = br.readLine();
			if (line == null) throw new IOException("File ket qua rong: " + p);
			return line;
		} finally {
			br.close();
		}
	}

	/** Tên counter số Map task (tránh phụ thuộc enum riêng của phiên bản Hadoop). */
	private static final class JobCounterName {
		static final org.apache.hadoop.mapreduce.JobCounter LAUNCHED_MAPS =
				org.apache.hadoop.mapreduce.JobCounter.TOTAL_LAUNCHED_MAPS;
	}

	@Override
	public int run(String[] args) throws Exception {
		Configuration c = getConf();
		String input = c.get("input");
		String output = c.get("output");
		if (input == null || output == null) {
			System.err.println("Usage: TrainingJob -Dinput=<dir> -Doutput=<dir> "
					+ "[-Depochs=50] [-DlearningRate=1.0] [-DnumFeatures=7]");
			return 2;
		}
		String w = runTraining(c, new Path(input), new Path(output),
				c.getInt("epochs", 50), c.getInt("numFeatures", 7),
				c.getDouble("learningRate", DEFAULT_LEARNING_RATE));
		return (w != null) ? 0 : 1;
	}

	public static void main(String[] args) throws Exception {
		System.exit(ToolRunner.run(new Configuration(), new TrainingJob(), args));
	}
}
