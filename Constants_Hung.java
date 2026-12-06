package common;

public final class Constants {
    private Constants() {}

    public static final int NUM_FEATURES = 8;
    public static final int LABEL_INDEX = 8;
    public static final int TOTAL_COLUMNS = 9;

    public static final String TRAIN_RATIO_KEY = "preprocessing.split.train.ratio";
    public static final double DEFAULT_TRAIN_RATIO = 0.8;
    public static final long DEFAULT_RANDOM_SEED = 42L;

    public enum CleanCounter {
        TOTAL_LINES,
        HEADER_SKIPPED,
        EMPTY_LINE,
        BAD_COLUMN_COUNT,
        NON_NUMERIC_VALUE,
        INVALID_VALUE,
        CLEAN_RECORDS
    }

    public enum SplitCounter {
        TRAIN_RECORDS,
        TEST_RECORDS
    }
}