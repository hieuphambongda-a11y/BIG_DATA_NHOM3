package common;

public final class Utils {
    private Utils() {}

    public static boolean isHeader(String line) {
        if (line == null) {
            return false;
        }
        String trimmed = line.trim().toLowerCase();
        return trimmed.startsWith("pregnancies,")
                || trimmed.contains("diabetespedigreefunction")
                || trimmed.endsWith(",outcome");
    }

    public static String[] splitCsv(String line) {
        String[] parts = line.split(",", -1);
        for (int i = 0; i < parts.length; i++) {
            parts[i] = parts[i].trim();
        }
        return parts;
    }

    public static Double tryParseDouble(String value) {
        if (value == null || value.isEmpty()) {
            return null;
        }
        try {
            double v = Double.parseDouble(value);
            if (Double.isNaN(v) || Double.isInfinite(v)) {
                return null;
            }
            return v;
        } catch (NumberFormatException e) {
            return null;
        }
    }

    public static double sigmoid(double z) {
        if (z >= 0) {
            double expNeg = Math.exp(-z);
            return 1.0 / (1.0 + expNeg);
        } else {
            double expPos = Math.exp(z);
            return expPos / (1.0 + expPos);
        }
    }
}