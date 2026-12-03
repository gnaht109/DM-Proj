# IT160IU Project - Heart Disease Data Mining

Team project: classification of heart disease status with Weka (Java).

## Structure
| Folder | Content |
|---|---|
| `data/raw/` | Original `heart_disease.csv` |
| `data/processed/` | Step 1 output (Member A): `heart_disease_train.arff` (8,000), `heart_disease_test.arff` (2,000), `heart_disease_clean.arff` (all 10,000, for cross-validation) |
| `code/java/` | Maven project. `src/main/java/` holds Step 1 (`DataPreprocessor`, `ChartGenerator`); Steps 2-4 go here too |
| `report/` | `Step1_Report_MemberA.docx`, `figures/` (Step 1 charts) |
| `tools/` | Helper script that builds the Step 1 report docx |
| `docs/` | Assignment PDF, meeting notes |

## Data contract (everyone follows this)
- Use ONLY the ARFF files in `data/processed/`. Do not create other splits.
- Class attribute `Heart Disease Status` is the LAST column (`setClassIndex(numAttributes() - 1)`).
- Random seed: **42** everywhere.
- "None" in Alcohol Consumption means "does not drink" (a real category, not missing). Only 500 cells (0.24%) were truly missing and were imputed on the training set.
- Class balance is 80% No / 20% Yes: report precision, recall, F1 and AUC of class "Yes", not accuracy alone.
- SMOTE/resampling only on training data, inside cross-validation folds (use FilteredClassifier).
- Never hard-code file paths; take them from command-line arguments (absolute or relative).
- `heart_disease_clean.arff` was imputed on all rows (negligible, ~0.24% missing). Mention this limitation if used for CV.

## Build and run (needs Java 17+ and Maven)
```
cd code/java
mvn compile
# Step 1 (regenerate data; optional)
mvn exec:java -Dexec.mainClass=DataPreprocessor -Dexec.args="../../data/raw/heart_disease.csv out"
```
NOTE: the build has not yet been tested by the PM. If `mvn` fails, tell the PM.

## Steps 2-4 (to be filled by Member B / C)
**Step 2 (Member B, done):** `Step2Classifier.java`, baseline J48. Saved model in `models/DECISIONTREE` (identical copy `DECISIONTREE.model`), evaluation in `results/step2/`, report `report/Step2_Report_MemberB.docx`.
```
java -cp "out;<weka.jar>" Step2Classifier data/processed/heart_disease_train.arff data/processed/heart_disease_test.arff <output_dir>
```
Baseline result on test: accuracy 73.0%, class Yes precision 0.190 / recall 0.108 / F1 0.137, AUC 0.501 (chance level; below the 80% majority baseline). Build 256 ms, predict 7.7 ms.

**Known issue:** the model was serialized with Weka 3.9.7. Agree on one Weka version for the team (pom.xml uses 3.8.6) and regenerate the model with it.

**Step 3 (Member C, done):** `Step3Improvement.java` trains and evaluates 4 models (RANDOMFOREST, BALANCED_RF, CLUSTER_FS_RF, SMO_STD) on the hold-out test set and with 10-fold CV (seed 42), with timings. Models are in `models/` (one copy each, no `.model` duplicate), results in `results/step3/`, report in `report/Step3_Report_MemberC.docx`.
```
java -cp "out;<weka.jar>" Step3Improvement data/processed/heart_disease_train.arff data/processed/heart_disease_test.arff data/processed/heart_disease_clean.arff <models_dir> <results_dir>
```
Result: no model is meaningfully better than chance (all AUC 0.500-0.525, noise level about +/-0.016). RANDOMFOREST and SMO_STD reach 80% accuracy only by predicting "No" for everyone. The PM corrected the report's timings (now taken from `results/step3/step3_metrics.csv`) and removed over-claims.

**Step 4 (to do):** evaluate the Step 2 J48 baseline with the same 10-fold CV and timing so the comparison table is like for like; final comparison table, charts and remarks. Consider a cost-sensitive or threshold-adjusted model to improve Yes-recall.

## Team
| Member | Role | Owns |
|---|---|---|
| PM | Project manager | Integration, report merge, QA, presentation, submission |
| Member A (Huynh Van Quang Chien, ITCSIU22022) | Data | Step 1, EDA report section |
| Member B | Weka/Java | Step 2 baseline J48, CLI, `DECISIONTREE` model |
| Member C | Improvement/eval | Steps 3-4, comparison table |

## Git workflow
- `main` is always runnable. Use branches: `step2-baseline`, `step3-improve`, `report`. PM merges.
