import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.supervised.instance.ClassBalancer;

import java.io.File;
import java.io.PrintWriter;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * Step 4: Evaluation harness (10-fold CV + timing) for IT160IU group project.
 *
 * Usage:
 *   java -cp ".;<weka.jar>" EvalHarness <clean.arff> <train.arff> <test.arff> [outDir] [seed] [repeats]
 *
 *  - 10-fold CV (metrics) runs on clean.arff (all 10,000 rows).
 *  - Build time  = time to train on train.arff (mean of <repeats> runs).
 *  - Predict time = time to classify all of test.arff (mean of <repeats> runs).
 *  Outputs: <outDir>/results.csv, <outDir>/confusion.csv
 *
 * To add classifiers from Member B / C: add one line in buildClassifiers().
 * Wrap any filter / feature selection in FilteredClassifier / AttributeSelectedClassifier
 * so it is re-fitted inside every fold (no data leakage).
 */
public class EvalHarness {

    static Map<String, Classifier> buildClassifiers() throws Exception {
        Map<String, Classifier> m = new LinkedHashMap<>();
        // --- Baselines (Step 2, Member B uses default J48 = same as below) ---
        m.put("ZeroR", new ZeroR());
        m.put("NaiveBayes", new NaiveBayes());
        m.put("J48", new J48());

        // --- Step 3 (Member C): needs Step3Improvement.java compiled in the same folder ---
        m.put("RandomForest", Step3Improvement.buildRandomForest());
        m.put("BALANCED_RF", Step3Improvement.buildBalancedRandomForest());
        m.put("CLUSTER_FS_RF", Step3Improvement.buildClusteredFSRandomForest(12));
        m.put("SMO_STD", Step3Improvement.buildStandardizedSMO());

        // --- Extra comparison: class balancing on a single tree ---
        FilteredClassifier balancedJ48 = new FilteredClassifier();
        balancedJ48.setFilter(new ClassBalancer());
        balancedJ48.setClassifier(new J48());
        m.put("ClassBalancer+J48", balancedJ48);

        return m;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: EvalHarness <clean.arff> <train.arff> <test.arff> [outDir] [seed] [repeats]");
            System.exit(1);
        }
        File cleanF = new File(args[0]), trainF = new File(args[1]), testF = new File(args[2]);
        File outDir = new File(args.length > 3 ? args[3] : "results");
        int seed = args.length > 4 ? Integer.parseInt(args[4]) : 1;
        int repeats = args.length > 5 ? Integer.parseInt(args[5]) : 5;
        for (File f : new File[]{cleanF, trainF, testF}) {
            if (!f.isFile()) { System.err.println("File not found: " + f.getAbsolutePath()); System.exit(1); }
        }
        if (!outDir.exists() && !outDir.mkdirs()) { System.err.println("Cannot create " + outDir.getAbsolutePath()); System.exit(1); }

        Instances clean = load(cleanF), train = load(trainF), test = load(testF);
        if (!train.equalHeaders(test)) throw new IllegalStateException(train.equalHeadersMsg(test));
        int yes = clean.classAttribute().indexOfValue("Yes");
        if (yes < 0) throw new IllegalStateException("Class value 'Yes' not found");

        try (PrintWriter res = new PrintWriter(new File(outDir, "results.csv"), "UTF-8");
             PrintWriter conf = new PrintWriter(new File(outDir, "confusion.csv"), "UTF-8")) {
            res.println("Classifier,CV_Accuracy,CV_Precision_Yes,CV_Recall_Yes,CV_F1_Yes,CV_AUC,CV_Kappa,"
                    + "Test_Accuracy,Test_Recall_Yes,Test_F1_Yes,Build_ms,Predict_ms,CV_total_s");
            conf.println("Classifier,TN,FP,FN,TP");

            for (Map.Entry<String, Classifier> e : buildClassifiers().entrySet()) {
                String name = e.getKey();
                Classifier proto = e.getValue();
                System.out.println(">> " + name);

                // 1) 10-fold CV on the full clean set (stratified, seeded)
                long t0 = System.nanoTime();
                Evaluation cv = new Evaluation(clean);
                cv.crossValidateModel(AbstractClassifier.makeCopy(proto), clean, 10, new Random(seed));
                double cvSec = (System.nanoTime() - t0) / 1e9;

                // 2) Timing: build on train, predict on test (warm-up run first, then average)
                Classifier warm = AbstractClassifier.makeCopy(proto);
                warm.buildClassifier(train);
                double buildMs = 0, predMs = 0;
                Classifier last = null;
                for (int r = 0; r < repeats; r++) {
                    Classifier c = AbstractClassifier.makeCopy(proto);
                    long b0 = System.nanoTime();
                    c.buildClassifier(train);
                    buildMs += (System.nanoTime() - b0) / 1e6;
                    long p0 = System.nanoTime();
                    for (int i = 0; i < test.numInstances(); i++) c.classifyInstance(test.instance(i));
                    predMs += (System.nanoTime() - p0) / 1e6;
                    last = c;
                }
                buildMs /= repeats;
                predMs /= repeats;

                // 3) Hold-out metrics (model trained on train.arff, evaluated on test.arff)
                Evaluation ho = new Evaluation(train);
                ho.evaluateModel(last, test);

                res.printf(Locale.US, "%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f%n",
                        name, cv.pctCorrect() / 100, cv.precision(yes), cv.recall(yes), cv.fMeasure(yes),
                        cv.areaUnderROC(yes), cv.kappa(),
                        ho.pctCorrect() / 100, ho.recall(yes), ho.fMeasure(yes), buildMs, predMs, cvSec);

                double[][] cm = cv.confusionMatrix(); // [actual][predicted]
                int no = 1 - yes;
                conf.printf(Locale.US, "%s,%.0f,%.0f,%.0f,%.0f%n", name,
                        cm[no][no], cm[no][yes], cm[yes][no], cm[yes][yes]);
            }
        }
        System.out.println("Done. See " + outDir.getAbsolutePath());
    }

    private static Instances load(File f) throws Exception {
        Instances d = DataSource.read(f.getPath());
        d.setClassIndex(d.numAttributes() - 1);
        return d;
    }
}
