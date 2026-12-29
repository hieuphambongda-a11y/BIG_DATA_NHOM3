package com.diabetes.main;

import com.diabetes.preprocessing.CleanJob;
import com.diabetes.preprocessing.NormalizeJob;
import com.diabetes.preprocessing.SplitJob;
import com.diabetes.preprocessing.SplitMapper;
import com.diabetes.preprocessing.StatsJob;
import com.diabetes.testing.TestJob;
import com.diabetes.training.TrainingJob;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.util.GenericOptionsParser;

// Clean -> Split -> Stats -> Normalize -> Training -> Testing
public class PipelineDriver {

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        String[] a = new GenericOptionsParser(conf, args).getRemainingArgs();
        if (a.length > 2) {
            System.err.println("Usage: PipelineDriver [-Dkey=value ...] [inputCsv] [baseDir]");
            System.exit(2);
        }
        String base = a.length == 2 ? a[1] : "/diabetes";
        String input = a.length >= 1 ? a[0] : base + "/input/diabetes_4000.csv";

        Path inputPath = new Path(input);
        if (!inputPath.getFileSystem(conf).exists(inputPath)) {
            System.err.println("Chua co file input: " + input
                    + "\nNap bang: hdfs dfs -put diabetes_4000.csv " + input);
            System.exit(1);
        }

        String cleaned = base + "/cleaned";
        String split = base + "/split";
        String stats = base + "/stats";
        String normTrain = base + "/normalized/train";
        String normTest = base + "/normalized/test";
        String model = base + "/model";
        String evaluation = base + "/evaluation";

        long start = System.currentTimeMillis();

        title("1. Clean");
        check(CleanJob.run(conf, input, cleaned), "Clean");
        title("2. Split");
        check(SplitJob.run(conf, cleaned, split,
                SplitMapper.DEFAULT_TRAIN_RATIO, SplitMapper.DEFAULT_SEED), "Split");
        title("3. Stats");
        check(StatsJob.run(conf, split + "/train", stats), "Stats");
        title("4. Normalize");
        check(NormalizeJob.run(conf, split + "/train", normTrain, stats), "Normalize train");
        check(NormalizeJob.run(conf, split + "/test", normTest, stats), "Normalize test");
        title("5. Training");
        check(TrainingJob.run(conf, normTrain, model), "Training");
        title("6. Testing");
        check(TestJob.run(conf, normTest, model + "/final/weights.txt", evaluation), "Testing");

        System.out.println("PIPELINE HOAN TAT sau "
                + (System.currentTimeMillis() - start) / 1000 + " giay. Ket qua o " + base);
    }

    private static void title(String name) {
        System.out.println("\n########## " + name + " ##########");
    }

    private static void check(boolean ok, String step) {
        if (!ok) {
            System.err.println("Pipeline dung tai buoc " + step);
            System.exit(1);
        }
    }
}
