import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.functions.SMO;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.trees.RandomForest;
import weka.clusterers.SimpleKMeans;
import weka.core.Attribute;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.supervised.attribute.AttributeSelection;
import weka.filters.supervised.instance.ClassBalancer;
import weka.filters.unsupervised.attribute.AddCluster;
import weka.filters.unsupervised.attribute.Standardize;

import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Random;

/**
 * Step 3 (Member C): Improvement Models, Binary Model Persistence,
 * Hold-out Test & 10-Fold Cross-Validation Evaluation.
 */
public class Step3Improvement {

    private static final int SEED = 42;
    private static final int RF_TREES = 100;
    private static final int KMEANS_CLUSTERS = 3;
    private static final int DEFAULT_TOP_FEATURES = 12;

    public static Classifier buildRandomForest() {
        RandomForest rf = new RandomForest();
        rf.setNumIterations(RF_TREES);
        rf.setSeed(SEED);
        return rf;
    }

    public static Classifier buildBalancedRandomForest() {
        ClassBalancer balancer = new ClassBalancer();
        RandomForest rf = new RandomForest();
        rf.setNumIterations(RF_TREES);
        rf.setSeed(SEED);

        FilteredClassifier fc = new FilteredClassifier();
        fc.setFilter(balancer);
        fc.setClassifier(rf);
        return fc;
    }

    public static Classifier buildClusteredFSRandomForest(int numToSelect) throws Exception {
        SimpleKMeans kmeans = new SimpleKMeans();
        kmeans.setNumClusters(KMEANS_CLUSTERS);
        kmeans.setSeed(SEED);

        AddCluster addCluster = new AddCluster();
        addCluster.setClusterer(kmeans);

        AttributeSelection attrSel = new AttributeSelection();
        attrSel.setEvaluator(new InfoGainAttributeEval());
        Ranker ranker = new Ranker();
        ranker.setNumToSelect(numToSelect);
        attrSel.setSearch(ranker);

        MultiFilter pipeline = new MultiFilter();
        pipeline.setFilters(new Filter[]{addCluster, attrSel});

        RandomForest rf = new RandomForest();
        rf.setNumIterations(RF_TREES);
        rf.setSeed(SEED);

        FilteredClassifier fc = new FilteredClassifier();
        fc.setFilter(pipeline);
        fc.setClassifier(rf);
        return fc;
    }

    public static Classifier buildStandardizedSMO() {
        SMO smo = new SMO();
        smo.setRandomSeed(SEED);

        FilteredClassifier fc = new FilteredClassifier();
        fc.setFilter(new Standardize());
        fc.setClassifier(smo);
        return fc;
    }

    private static File resolvePath(String rawPath) {
        File direct = new File(rawPath);
        if (direct.exists()) {
            return direct;
        }
        File parent = new File("..", rawPath);
        return parent.exists() ? parent : direct;
    }

    private static Instances loadDataset(String rawPath) throws Exception {
        File file = resolvePath(rawPath);
        if (!file.exists() || !file.isFile()) {
            throw new IllegalArgumentException("ARFF file not found: " + file.getAbsolutePath());
        }
        Instances data = DataSource.read(file.getAbsolutePath());
        data.setClassIndex(data.numAttributes() - 1);
        return data;
    }

    private static int getYesClassIndex(Instances data) {
        int idx = data.classAttribute().indexOfValue("Yes");
        return (idx >= 0) ? idx : 1;
    }

    private static void saveBinaryModel(File modelsDir, String name, Classifier model) throws Exception {
        File modelExt = new File(modelsDir, name + ".model");
        File modelNoExt = new File(modelsDir, name);
        SerializationHelper.write(modelExt.getAbsolutePath(), model);
        Files.copy(modelExt.toPath(), modelNoExt.toPath(), StandardCopyOption.REPLACE_EXISTING);
    }

    private static void evaluateVariant(
            String modelName,
            Classifier model,
            Instances train,
            Instances test,
            Instances cleanFull,
            File modelsDir,
            PrintWriter reportOut,
            PrintWriter csvOut
    ) throws Exception {
        int yesIdx = getYesClassIndex(train);

        long tTrain0 = System.nanoTime();
        model.buildClassifier(train);
        double trainMs = (System.nanoTime() - tTrain0) / 1_000_000.0;

        saveBinaryModel(modelsDir, modelName, model);

        Evaluation testEval = new Evaluation(train);
        long tTest0 = System.nanoTime();
        testEval.evaluateModel(model, test);
        double testMs = (System.nanoTime() - tTest0) / 1_000_000.0;

        Classifier cvModel = AbstractClassifier.makeCopy(model);
        Evaluation cvEval = new Evaluation(cleanFull);
        long tCv0 = System.nanoTime();
        cvEval.crossValidateModel(cvModel, cleanFull, 10, new Random(SEED));
        double cvMs = (System.nanoTime() - tCv0) / 1_000_000.0;

        String block = String.format(
                "------------------------------------------------------------%n" +
                "Model: %s (Saved: models/%s & models/%s.model)%n" +
                "  [Hold-out Test 2,000] Acc=%.2f%% | Yes-Prec=%.4f | Yes-Rec=%.4f | Yes-F1=%.4f | Yes-AUC=%.4f | Train=%.2f ms | Pred=%.2f ms%n" +
                "  [10-Fold CV 10,000]   Acc=%.2f%% | Yes-Prec=%.4f | Yes-Rec=%.4f | Yes-F1=%.4f | Yes-AUC=%.4f | CV=%.2f ms%n",
                modelName, modelName, modelName,
                testEval.pctCorrect(),
                testEval.precision(yesIdx),
                testEval.recall(yesIdx),
                testEval.fMeasure(yesIdx),
                testEval.areaUnderROC(yesIdx),
                trainMs,
                testMs,
                cvEval.pctCorrect(),
                cvEval.precision(yesIdx),
                cvEval.recall(yesIdx),
                cvEval.fMeasure(yesIdx),
                cvEval.areaUnderROC(yesIdx),
                cvMs
        );

        System.out.print(block);
        reportOut.print(block);
        reportOut.println(testEval.toMatrixString("  Confusion Matrix (Test Set)"));

        csvOut.printf("%s,%.2f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%.4f,%.2f%n",
                modelName,
                testEval.pctCorrect(),
                testEval.precision(yesIdx),
                testEval.recall(yesIdx),
                testEval.fMeasure(yesIdx),
                testEval.areaUnderROC(yesIdx),
                trainMs,
                testMs,
                cvEval.pctCorrect(),
                cvEval.precision(yesIdx),
                cvEval.recall(yesIdx),
                cvEval.fMeasure(yesIdx),
                cvEval.areaUnderROC(yesIdx),
                cvMs
        );
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: java Step3Improvement <train_arff> <test_arff> <clean_full_arff> [models_dir] [results_dir]");
            System.exit(1);
        }
        String trainPath = args[0];
        String testPath = args[1];
        String cleanPath = args[2];
        String modelsDirPath = args.length > 3 ? args[3] : "models";
        String resultsDirPath = args.length > 4 ? args[4] : "results";

        Instances train = loadDataset(trainPath);
        Instances test = loadDataset(testPath);
        Instances clean = loadDataset(cleanPath);

        if (!train.equalHeaders(test)) {
            throw new IllegalStateException("Train and Test headers do not match:\n" + train.equalHeadersMsg(test));
        }

        File modelsDir = new File(modelsDirPath);
        File resultsDir = new File(resultsDirPath);
        modelsDir.mkdirs();
        resultsDir.mkdirs();

        File reportFile = new File(resultsDir, "step3_evaluation.txt");
        File csvFile = new File(resultsDir, "step3_metrics.csv");
        int numFeaturesToKeep = Math.min(DEFAULT_TOP_FEATURES, train.numAttributes() - 1);

        try (
                PrintWriter reportOut = new PrintWriter(
                        new OutputStreamWriter(new FileOutputStream(reportFile), StandardCharsets.UTF_8));
                PrintWriter csvOut = new PrintWriter(
                        new OutputStreamWriter(new FileOutputStream(csvFile), StandardCharsets.UTF_8))
        ) {
            String header = "=== STEP 3: IMPROVEMENT MODELS EVALUATION (SEED=" + SEED + ") ===\n"
                    + "Train : " + new File(trainPath).getAbsolutePath() + " (" + train.numInstances() + " rows)\n"
                    + "Test  : " + new File(testPath).getAbsolutePath() + " (" + test.numInstances() + " rows)\n"
                    + "Clean : " + new File(cleanPath).getAbsolutePath() + " (" + clean.numInstances() + " rows)\n\n";
            System.out.print(header);
            reportOut.print(header);

            csvOut.println("Model,Test_Acc,Test_Yes_Prec,Test_Yes_Rec,Test_Yes_F1,Test_Yes_AUC,Train_ms,Test_ms,CV10_Acc,CV10_Yes_Prec,CV10_Yes_Rec,CV10_Yes_F1,CV10_Yes_AUC,CV10_ms");

            evaluateVariant("RANDOMFOREST", buildRandomForest(), train, test, clean, modelsDir, reportOut, csvOut);
            evaluateVariant("BALANCED_RF", buildBalancedRandomForest(), train, test, clean, modelsDir, reportOut, csvOut);
            evaluateVariant("CLUSTER_FS_RF", buildClusteredFSRandomForest(numFeaturesToKeep), train, test, clean, modelsDir, reportOut, csvOut);
            evaluateVariant("SMO_STD", buildStandardizedSMO(), train, test, clean, modelsDir, reportOut, csvOut);
        }

        System.out.println("\nStep 3 finished! Saved models in: " + modelsDir.getAbsolutePath());
        System.out.println("Saved evaluation report & CSV in: " + resultsDir.getAbsolutePath());
    }
}