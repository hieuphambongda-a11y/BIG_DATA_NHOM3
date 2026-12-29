package com.diabetes.training;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FSDataOutputStream;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.JobCounter;
import org.apache.hadoop.mapreduce.TaskCounter;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.GenericOptionsParser;

// Moi epoch la mot job; trong so moi la dau vao cua epoch sau
public class TrainingJob {

    public static final double DEFAULT_LEARNING_RATE = 1.0;

    public static boolean run(Configuration baseConf, String input, String output) throws Exception {
        int epochs = baseConf.getInt("epochs", 50);
        int numFeatures = baseConf.getInt("numFeatures", 7);
        double learningRate = baseConf.getDouble("learningRate", DEFAULT_LEARNING_RATE);

        Path outRoot = new Path(output);
        FileSystem fs = outRoot.getFileSystem(baseConf);
        fs.delete(outRoot, true);

        StringBuilder init = new StringBuilder("0");
        for (int i = 0; i < numFeatures; i++) init.append(",0");
        String weights = init.toString();

        for (int e = 1; e <= epochs; e++) {
            Path outDir = new Path(outRoot, "epoch-" + e);
            Configuration conf = new Configuration(baseConf);
            conf.set("weights", weights);
            conf.setDouble("learningRate", learningRate);

            Job job = Job.getInstance(conf, "LR epoch " + e);
            job.setJarByClass(TrainingJob.class);
            job.setMapperClass(LRMapper.class);
            job.setCombinerClass(LRCombiner.class);
            job.setReducerClass(LRReducer.class);
            job.setNumReduceTasks(1);
            job.setMapOutputKeyClass(Text.class);
            job.setMapOutputValueClass(GradientWritable.class);
            job.setOutputKeyClass(NullWritable.class);
            job.setOutputValueClass(Text.class);

            FileInputFormat.addInputPath(job, new Path(input));
            FileOutputFormat.setOutputPath(job, outDir);

            if (!job.waitForCompletion(false)) {
                System.err.println("Epoch " + e + " that bai");
                return false;
            }

            String[] parts = readFirstLine(fs, new Path(outDir, "part-r-00000")).split(" ");
            Counters c = job.getCounters();
            System.out.println("Epoch " + e + " - Loss = " + parts[0]
                    + " | Map tasks = " + c.findCounter(JobCounter.TOTAL_LAUNCHED_MAPS).getValue()
                    + " | Combine in/out = "
                    + c.findCounter(TaskCounter.COMBINE_INPUT_RECORDS).getValue() + "/"
                    + c.findCounter(TaskCounter.COMBINE_OUTPUT_RECORDS).getValue());
            weights = parts[1];
        }

        System.out.println("Trong so cuoi: " + weights);
        try (FSDataOutputStream out = fs.create(new Path(outRoot, "final/weights.txt"), true)) {
            out.write((weights + "\n").getBytes(StandardCharsets.UTF_8));
        }
        return true;
    }

    private static String readFirstLine(FileSystem fs, Path p) throws IOException {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(fs.open(p), StandardCharsets.UTF_8))) {
            String line = br.readLine();
            if (line == null) throw new IOException("File ket qua rong: " + p);
            return line;
        }
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        String input = a.length == 2 ? a[0] : conf.get("input", "/diabetes/normalized/train");
        String output = a.length == 2 ? a[1] : conf.get("output", "/diabetes/model");
        System.exit(run(conf, input, output) ? 0 : 1);
    }
}
