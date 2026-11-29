import weka.attributeSelection.InfoGainAttributeEval;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.ArffSaver;
import weka.filters.Filter;
import weka.filters.supervised.instance.StratifiedRemoveFolds;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Step 1: Data Cleaning, Preparation, and Exploratory Analysis
 * IT160IU Data Mining - Group Project (Member A)
 *
 * Usage:
 *   java -cp ".;<path_to_weka.jar>" DataPreprocessor <input_csv_path> [output_dir]
 * Supports both relative and absolute paths for input CSV and output directory.
 */
public class DataPreprocessor {

    private static final String[] COL_NAMES = {
        "Age", "Gender", "Blood Pressure", "Cholesterol Level",
        "Exercise Habits", "Smoking", "Family Heart Disease", "Diabetes",
        "BMI", "High Blood Pressure", "Low HDL Cholesterol", "High LDL Cholesterol",
        "Alcohol Consumption", "Stress Level", "Sleep Hours", "Sugar Consumption",
        "Triglyceride Level", "Fasting Blood Sugar", "CRP Level", "Homocysteine Level",
        "Heart Disease Status"
    };

    private static final boolean[] IS_NUMERIC = {
        true, false, true, true,
        false, false, false, false,
        true, false, false, false,
        false, false, true, false,
        true, true, true, true,
        false
    };

    private static final Map<Integer, List<String>> NOMINAL_VALUES = new LinkedHashMap<>();
    static {
        NOMINAL_VALUES.put(1, Arrays.asList("Male", "Female"));
        NOMINAL_VALUES.put(4, Arrays.asList("Low", "Medium", "High"));
        NOMINAL_VALUES.put(5, Arrays.asList("No", "Yes"));
        NOMINAL_VALUES.put(6, Arrays.asList("No", "Yes"));
        NOMINAL_VALUES.put(7, Arrays.asList("No", "Yes"));
        NOMINAL_VALUES.put(9, Arrays.asList("No", "Yes"));
        NOMINAL_VALUES.put(10, Arrays.asList("No", "Yes"));
        NOMINAL_VALUES.put(11, Arrays.asList("No", "Yes"));
        NOMINAL_VALUES.put(12, Arrays.asList("None", "Low", "Medium", "High"));
        NOMINAL_VALUES.put(13, Arrays.asList("Low", "Medium", "High"));
        NOMINAL_VALUES.put(15, Arrays.asList("Low", "Medium", "High"));
        NOMINAL_VALUES.put(20, Arrays.asList("No", "Yes"));
    }

    public static void main(String[] args) throws Exception {
        String inputPath = args.length > 0 ? args[0] : "heart_disease.csv";
        String outputDirPath = args.length > 1 ? args[1] : "datasets";

        File inputFile = resolveInputFile(inputPath);
        if (!inputFile.exists() || !inputFile.isFile()) {
            System.err.println("Error: Input CSV file not found: " + inputFile.getAbsolutePath());
            System.exit(1);
        }

        File outputDir = new File(outputDirPath);
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            System.err.println("Error: Could not create output directory: " + outputDir.getAbsolutePath());
            System.exit(1);
        }

        System.out.println("=== STEP 1: DATA PREPROCESSING & ANALYSIS ===");
        System.out.println("Input CSV  : " + inputFile.getAbsolutePath());
        System.out.println("Output Dir : " + outputDir.getAbsolutePath());

        // 1. Build schema & load CSV into Weka Instances (preserving '?' for missing values)
        Instances rawData = loadCsvToInstances(inputFile);
        rawData.setClassIndex(rawData.numAttributes() - 1);

        printDatasetSummary("RAW DATASET (Before Imputation)", rawData);

        // 2. Stratified 80/20 Train/Test Split BEFORE imputation (prevents data leakage)
        StratifiedRemoveFolds trainFoldFilter = new StratifiedRemoveFolds();
        trainFoldFilter.setNumFolds(5);
        trainFoldFilter.setFold(1);
        trainFoldFilter.setSeed(42);
        trainFoldFilter.setInvertSelection(true);
        trainFoldFilter.setInputFormat(rawData);
        Instances rawTrain = Filter.useFilter(rawData, trainFoldFilter);

        StratifiedRemoveFolds testFoldFilter = new StratifiedRemoveFolds();
        testFoldFilter.setNumFolds(5);
        testFoldFilter.setFold(1);
        testFoldFilter.setSeed(42);
        testFoldFilter.setInvertSelection(false);
        testFoldFilter.setInputFormat(rawData);
        Instances rawTest = Filter.useFilter(rawData, testFoldFilter);

        // 3. Fit ReplaceMissingValues ONLY on training set, then apply to both train & test
        ReplaceMissingValues imputerTrainTest = new ReplaceMissingValues();
        imputerTrainTest.setInputFormat(rawTrain);
        Instances cleanTrain = Filter.useFilter(rawTrain, imputerTrainTest);
        Instances cleanTest = Filter.useFilter(rawTest, imputerTrainTest);

        // Verify exact header compatibility for Member B
        if (!cleanTrain.equalHeaders(cleanTest)) {
            throw new IllegalStateException("Header mismatch between train and test ARFF!\n"
                    + cleanTrain.equalHeadersMsg(cleanTest));
        }

        // 4. Also produce full clean dataset (for Member C's 10-fold cross-validation)
        ReplaceMissingValues imputerFull = new ReplaceMissingValues();
        imputerFull.setInputFormat(rawData);
        Instances cleanFull = Filter.useFilter(rawData, imputerFull);

        printDatasetSummary("CLEAN TRAIN SET (80% Stratified)", cleanTrain);
        printDatasetSummary("CLEAN TEST SET (20% Stratified)", cleanTest);
        printDatasetSummary("CLEAN FULL DATASET (100% for 10-fold CV)", cleanFull);

        // 5. Feature relevance analysis using Weka InfoGainAttributeEval
        printInfoGainRanking(cleanFull);

        // 6. Save ARFF files
        saveArff(cleanTrain, new File(outputDir, "heart_disease_train.arff"));
        saveArff(cleanTest, new File(outputDir, "heart_disease_test.arff"));
        saveArff(cleanFull, new File(outputDir, "heart_disease_clean.arff"));

        System.out.println("\nStep 1 completed successfully! Train/Test headers verified equal: "
                + cleanTrain.equalHeaders(cleanTest));
    }

    private static File resolveInputFile(String path) {
        File direct = new File(path);
        if (direct.exists()) {
            return direct;
        }
        File parentFallback = new File("..", path);
        if (parentFallback.exists()) {
            return parentFallback;
        }
        return direct;
    }

    private static Instances loadCsvToInstances(File csvFile) throws Exception {
        ArrayList<Attribute> attrs = new ArrayList<>();
        for (int i = 0; i < COL_NAMES.length; i++) {
            if (IS_NUMERIC[i]) {
                attrs.add(new Attribute(COL_NAMES[i]));
            } else {
                attrs.add(new Attribute(COL_NAMES[i], NOMINAL_VALUES.get(i)));
            }
        }

        Instances data = new Instances("heart_disease", attrs, 10000);
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(csvFile), StandardCharsets.UTF_8))) {
            String headerLine = br.readLine();
            if (headerLine == null) {
                throw new IllegalArgumentException("Empty CSV file: " + csvFile.getAbsolutePath());
            }

            String line;
            int rowNum = 1;
            while ((line = br.readLine()) != null) {
                rowNum++;
                if (line.trim().isEmpty()) {
                    continue;
                }
                String[] tokens = line.split(",", -1);
                if (tokens.length != COL_NAMES.length) {
                    throw new IllegalArgumentException("Row " + rowNum + " has " + tokens.length
                            + " columns, expected " + COL_NAMES.length);
                }
                double[] vals = new double[COL_NAMES.length];
                for (int c = 0; c < COL_NAMES.length; c++) {
                    String val = tokens[c].trim();
                    if (val.isEmpty() || val.equals("?") || val.equalsIgnoreCase("NA")
                            || val.equalsIgnoreCase("NaN") || val.equalsIgnoreCase("null")) {
                        vals[c] = Utils.missingValue();
                    } else if (IS_NUMERIC[c]) {
                        vals[c] = Double.parseDouble(val);
                    } else {
                        int idx = attrs.get(c).indexOfValue(val);
                        if (idx < 0) {
                            throw new IllegalArgumentException("Unexpected nominal value '" + val
                                    + "' in column '" + COL_NAMES[c] + "' at row " + rowNum);
                        }
                        vals[c] = idx;
                    }
                }
                Instance inst = new DenseInstance(1.0, vals);
                inst.setDataset(data);
                data.add(inst);
            }
        }
        return data;
    }

    private static void printDatasetSummary(String title, Instances data) {
        System.out.println("\n--- " + title + " ---");
        System.out.println("Instances: " + data.numInstances() + " | Attributes: " + data.numAttributes());
        int totalMissing = 0;
        for (int a = 0; a < data.numAttributes(); a++) {
            totalMissing += data.attributeStats(a).missingCount;
        }
        System.out.println("Total missing cells: " + totalMissing);
        int classIdx = data.classIndex();
        int[] counts = data.attributeStats(classIdx).nominalCounts;
        System.out.printf("Class distribution (%s): No=%d (%.2f%%), Yes=%d (%.2f%%)%n",
                data.classAttribute().name(),
                counts[0], 100.0 * counts[0] / data.numInstances(),
                counts[1], 100.0 * counts[1] / data.numInstances());
    }

    private static void printInfoGainRanking(Instances data) throws Exception {
        InfoGainAttributeEval eval = new InfoGainAttributeEval();
        eval.buildEvaluator(data);
        System.out.println("\n--- Feature Relevance (Information Gain vs Heart Disease Status) ---");
        List<double[]> scores = new ArrayList<>();
        for (int i = 0; i < data.numAttributes() - 1; i++) {
            scores.add(new double[]{i, eval.evaluateAttribute(i)});
        }
        scores.sort((a, b) -> Double.compare(b[1], a[1]));
        for (double[] pair : scores) {
            int idx = (int) pair[0];
            System.out.printf("  %-24s : %.6f%n", data.attribute(idx).name(), pair[1]);
        }
    }

    private static void saveArff(Instances data, File outFile) throws Exception {
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(outFile);
        saver.writeBatch();
        System.out.println("Saved ARFF: " + outFile.getAbsolutePath() + " (" + data.numInstances() + " rows)");
    }
}
