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
Baseline: J48, model saved as `DECISIONTREE`. Evaluation: 10-fold CV, timing with `System.nanoTime()`.

## Team
| Member | Role | Owns |
|---|---|---|
| PM | Project manager | Integration, report merge, QA, presentation, submission |
| Member A (Huynh Van Quang Chien, ITCSIU22022) | Data | Step 1, EDA report section |
| Member B | Weka/Java | Step 2 baseline J48, CLI, `DECISIONTREE` model |
| Member C | Improvement/eval | Steps 3-4, comparison table |

## Git workflow
- `main` is always runnable. Use branches: `step2-baseline`, `step3-improve`, `report`. PM merges.
