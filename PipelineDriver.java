package com.diabetes.main;

import com.diabetes.preprocessing.CleanJob;
import com.diabetes.preprocessing.NormalizeJob;
import com.diabetes.preprocessing.SplitJob;
import com.diabetes.preprocessing.StatsJob;
import com.diabetes.testing.TestJob;
import com.diabetes.training.TrainingJob;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;

/**
 * Chạy cả pipeline bằng 1 lệnh: Clean -> Split -> Stats -> Normalize -> Training -> Testing.
 *
 *   hadoop jar diabetes.jar com.diabetes.main.PipelineDriver [-Depochs=50] [-DlearningRate=1.0] [inputCsv] [baseDir]
 *
 * Mặc định: inputCsv = /diabetes/input/diabetes_4000.csv, baseDir = /diabetes
 * Mỗi job tự xóa output cũ của nó nên chạy lại nhiều lần được.
 * Driver chỉ truyền đường dẫn và tham số, không đọc dữ liệu train/test.
 */
public class PipelineDriver extends Configured implements Tool {

    @Override
    public int run(String[] args) throws Exception {
        if (args.length > 2) {
            System.err.println("Usage: PipelineDriver [-Dkey=value ...] [inputCsv] [baseDir]");
            return 2;
        }
        String base = args.length == 2 ? args[1] : "/diabetes";
        String input = args.length >= 1 ? args[0] : base + "/input/diabetes_4000.csv";

        Path inputPath = new Path(input);
        if (!inputPath.getFileSystem(getConf()).exists(inputPath)) {
            System.err.println("Chua co file input tren HDFS: " + input
                    + "\nNap bang: hdfs dfs -put diabetes_4000.csv " + input);
            return 1;
        }

        String cleaned = base + "/cleaned";
        String split = base + "/split";
        String stats = base + "/stats";
        String normTrain = base + "/normalized/train";
        String normTest = base + "/normalized/test";
        String model = base + "/model";
        String evaluation = base + "/evaluation";

        long start = System.currentTimeMillis();

        step("1. Clean", new CleanJob(), input, cleaned);
        step("2. Split", new SplitJob(), cleaned, split);
        step("3. Stats", new StatsJob(), split + "/train", stats);
        step("4. Normalize train", new NormalizeJob(), split + "/train", normTrain, stats);
        step("4. Normalize test", new NormalizeJob(), split + "/test", normTest, stats);

        // TrainingJob nhận tham số qua cấu hình (-Dinput, -Doutput, ...)
        Configuration train = new Configuration(getConf());
        train.set("input", normTrain);
        train.set("output", model);
        step("5. Training", train, new TrainingJob());

        step("6. Testing", new TestJob(), normTest, model + "/final/weights.txt", evaluation);

        System.out.println("PIPELINE HOAN TAT sau "
                + (System.currentTimeMillis() - start) / 1000 + " giay. Ket qua o " + base);
        return 0;
    }

    private void step(String name, Tool job, String... args) throws Exception {
        step(name, new Configuration(getConf()), job, args);
    }

    /** Chạy một bước; thất bại thì dừng cả pipeline. */
    private void step(String name, Configuration conf, Tool job, String... args) throws Exception {
        System.out.println("\n########## " + name + " ##########");
        int code = ToolRunner.run(conf, job, args);
        if (code != 0) {
            throw new IllegalStateException("Pipeline dung tai buoc " + name + " (ma loi " + code + ")");
        }
    }

    public static void main(String[] args) throws Exception {
        System.exit(ToolRunner.run(new Configuration(), new PipelineDriver(), args));
    }
}
