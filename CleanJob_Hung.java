package preprocessing;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

public class CleanJob_Hung extends Configured implements Tool {

    @Override
    public int run(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: CleanJob <inputPath> <outputPath>");
            return 1;
        }

        Configuration conf = getConf();
        Job job = Job.getInstance(conf, "Diabetes 4000 Clean Job");
        job.setJarByClass(CleanJob_Hung.class);

        job.setMapperClass(CleanMapper_Hung.class);
        job.setNumReduceTasks(0);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        boolean success = job.waitForCompletion(true);
        if (success) {
            Counters c = job.getCounters();
            System.out.println("=== CLEAN JOB SUMMARY ===");
            System.out.println("TOTAL_READ     : " + c.findCounter(CleanMapper_Hung.CleanCounter.TOTAL_READ).getValue());
            System.out.println("HEADER_SKIPPED : " + c.findCounter(CleanMapper_Hung.CleanCounter.HEADER_SKIPPED).getValue());
            System.out.println("EMPTY_SKIPPED  : " + c.findCounter(CleanMapper_Hung.CleanCounter.EMPTY_SKIPPED).getValue());
            System.out.println("INVALID_FORMAT : " + c.findCounter(CleanMapper_Hung.CleanCounter.INVALID_FORMAT).getValue());
            System.out.println("INVALID_VALUE  : " + c.findCounter(CleanMapper_Hung.CleanCounter.INVALID_VALUE).getValue());
            System.out.println("CLEAN_RECORDS  : " + c.findCounter(CleanMapper_Hung.CleanCounter.CLEAN_RECORDS).getValue());
        }
        return success ? 0 : 1;
    }

    public static void main(String[] args) throws Exception {
        int exitCode = ToolRunner.run(new Configuration(), new CleanJob_Hung(), args);
        System.exit(exitCode);
    }
}