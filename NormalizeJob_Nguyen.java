package preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class NormalizeJob_Nguyen {

    public static boolean runNormalize(Configuration baseConf, String inputPath,
            String outputPath, String statsPath) throws Exception {
        Configuration conf = new Configuration(baseConf);
        conf.set(NormalizeMapper_Nguyen.STATS_PATH_CONF_KEY, statsPath);

        Path outPath = new Path(outputPath);
        FileSystem fs = FileSystem.get(conf);
        if (fs.exists(outPath)) {
            fs.delete(outPath, true);
        }

        Job job = Job.getInstance(conf, "Diabetes Feature Normalize: " + inputPath);
        job.setJarByClass(NormalizeJob_Nguyen.class);

        job.setMapperClass(NormalizeMapper_Nguyen.class);
        job.setNumReduceTasks(0);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(inputPath));
        FileOutputFormat.setOutputPath(job, outPath);

        return job.waitForCompletion(true);
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();

        if (args.length >= 3) {
            boolean ok = runNormalize(conf, args[0], args[1], args[2]);
            System.exit(ok ? 0 : 1);
        }

        boolean trainOk = runNormalize(conf,
                "/diabetes/split/train",
                "/diabetes/normalized/train",
                "/diabetes/stats");

        if (!trainOk) {
            System.err.println("Chuẩn hóa tập TRAIN thất bại!");
            System.exit(1);
        }

        boolean testOk = runNormalize(conf,
                "/diabetes/split/test",
                "/diabetes/normalized/test",
                "/diabetes/stats");

        System.exit(testOk ? 0 : 1);
    }
}