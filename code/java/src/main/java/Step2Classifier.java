import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

/**
 * Step 2 (Member B): Baseline Classification, Binary Model Persistence, and Test Prediction
 * Usage:
 *   java -cp ".;<weka.jar>" Step2Classifier <train_arff_path> <test_arff_path> [output_dir]
 * Supports both relative and absolute file paths.
 */
public class Step2Classifier {

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: java Step2Classifier <train_arff_path> <test_arff_path> [output_dir]");
            System.exit(1);
        }
        String trainPath = args[0];
        String testPath = args[1];
        String outputDirPath = args.length > 2 ? args[2] : ".";

        File trainFile = resolvePath(trainPath);
        File testFile = resolvePath(testPath);
        if (!trainFile.exists() || !testFile.exists()) {
            System.err.println("Error: Train or Test ARFF file not found!");
            System.err.println("  Train: " + trainFile.getAbsolutePath());
            System.err.println("  Test : " + testFile.getAbsolutePath());
            System.exit(1);
        }

        File outDir = new File(outputDirPath);
        File modelsDir = new File(outDir, "models");
        File resultsDir = new File(outDir, "results");
        modelsDir.mkdirs();
        resultsDir.mkdirs();

        // 1. Load Train and Test ARFF datasets
        Instances trainData = DataSource.read(trainFile.getAbsolutePath());
        Instances testData = DataSource.read(testFile.getAbsolutePath());
        trainData.setClassIndex(trainData.numAttributes() - 1);
        testData.setClassIndex(testData.numAttributes() - 1);

        if (!trainData.equalHeaders(testData)) {
            throw new IllegalStateException("Incompatible Train and Test headers:\n"
                    + trainData.equalHeadersMsg(testData));
        }

        // 2. Train Baseline J48 Decision Tree and measure build time
        J48 j48 = new J48();
        j48.setOptions(new String[]{"-C", "0.25", "-M", "2"});

        long tBuildStart = System.nanoTime();
        j48.buildClassifier(trainData);
        long tBuildEnd = System.nanoTime();
        double buildMs = (tBuildEnd - tBuildStart) / 1e6;

        // 3. Serialize binary model as DECISIONTREE and DECISIONTREE.model
        File modelFileNoExt = new File(modelsDir, "DECISIONTREE");
        File modelFileExt = new File(modelsDir, "DECISIONTREE.model");
        SerializationHelper.write(modelFileExt.getAbsolutePath(), j48);
        Files.copy(modelFileExt.toPath(), modelFileNoExt.toPath(), StandardCopyOption.REPLACE_EXISTING);

        // 4. Reload saved binary model to verify persistence & evaluate on test set
        Classifier loadedModel = (Classifier) SerializationHelper.read(modelFileExt.getAbsolutePath());
        Evaluation eval = new Evaluation(trainData);

        long tPredStart = System.nanoTime();
        eval.evaluateModel(loadedModel, testData);
        long tPredEnd = System.nanoTime();
        double predMs = (tPredEnd - tPredStart) / 1e6;

        // 5. Save per-instance test predictions CSV
        File predCsv = new File(resultsDir, "test_predictions.csv");
        try (PrintWriter pw = new PrintWriter(new OutputStreamWriter(new FileOutputStream(predCsv), StandardCharsets.UTF_8))) {
            pw.println("InstanceIndex,ActualClass,PredictedClass,Prob_No,Prob_Yes,Correct");
            for (int i = 0; i < testData.numInstances(); i++) {
                Instance inst = testData.instance(i);
                double predIdx = loadedModel.classifyInstance(inst);
                double[] dist = loadedModel.distributionForInstance(inst);
                String actual = testData.classAttribute().value((int) inst.classValue());
                String predicted = testData.classAttribute().value((int) predIdx);
                pw.printf("%d,%s,%s,%.4f,%.4f,%b%n",
                        i + 1, actual, predicted, dist[0], dist[1], actual.equals(predicted));
            }
        }

        // 6. Save & print evaluation report
        StringBuilder sb = new StringBuilder();
        sb.append("=== STEP 2: BASELINE J48 (DECISION TREE) EVALUATION ===\n");
        sb.append("Train file       : ").append(trainFile.getAbsolutePath()).append(" (").append(trainData.numInstances()).append(" rows)\n");
        sb.append("Test file        : ").append(testFile.getAbsolutePath()).append(" (").append(testData.numInstances()).append(" rows)\n");
        sb.append("Saved model      : ").append(modelFileExt.getAbsolutePath()).append(" (+ ").append(modelFileNoExt.getName()).append(")\n");
        sb.append(String.format("Build runtime    : %.2f ms%n", buildMs));
        sb.append(String.format("Predict runtime  : %.2f ms%n", predMs));
        sb.append(eval.toSummaryString("\n--- Test Set Summary ---\n", false));
        sb.append(eval.toClassDetailsString("\n--- Detailed Accuracy By Class ---\n"));
        sb.append(eval.toMatrixString("\n--- Confusion Matrix ---\n"));
        sb.append("\n--- Model Structure Summary ---\n");
        sb.append(loadedModel.toString()).append("\n");

        File evalTxt = new File(resultsDir, "step2_evaluation.txt");
        Files.writeString(evalTxt.toPath(), sb.toString(), StandardCharsets.UTF_8);

        System.out.println(sb.toString());
        System.out.println("Step 2 outputs written to: " + outDir.getAbsolutePath());
    }

    private static File resolvePath(String p) {
        File f = new File(p);
        if (f.exists()) return f;
        File parent = new File("..", p);
        return parent.exists() ? parent : f;
    }
}
