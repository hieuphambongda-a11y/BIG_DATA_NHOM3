package preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class StatsJob_Nguyen {

    public static boolean runStats(Configuration conf, String trainInputPath, String statsOutputPath)
            throws Exception {
        Path outPath = new Path(statsOutputPath);
        FileSystem fs = FileSystem.get(conf);
        if (fs.exists(outPath)) {
            fs.delete(outPath, true);
        }

        Job job = Job.getInstance(conf, "Diabetes Feature Stats");
        job.setJarByClass(StatsJob_Nguyen.class);

        job.setMapperClass(StatsMapper_Nguyen.class);
        job.setReducerClass(StatsReducer_Nguyen.class);
        job.setNumReduceTasks(1);

        job.setMapOutputKeyClass(IntWritable.class);
        job.setMapOutputValueClass(Text.class);
        job.setOutputKeyClass(IntWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(trainInputPath));
        FileOutputFormat.setOutputPath(job, outPath);

        return job.waitForCompletion(true);
    }

    public static void main(String[] args) throws Exception {
        String trainInput = (args.length >= 1) ? args[0] : "/diabetes/split/train";
        String statsOutput = (args.length >= 2) ? args[1] : "/diabetes/stats";

        Configuration conf = new Configuration();
        boolean success = runStats(conf, trainInput, statsOutput);
        System.exit(success ? 0 : 1);
    }
}