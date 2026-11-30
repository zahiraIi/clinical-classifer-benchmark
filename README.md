# Do Classic Classifiers Still Win Across the Patient Journey?

COGS 118A final project by Zahir Ali. A comparison in the style of Caruana and Niculescu-Mizil (2006):
seven classic classifiers against **TabICLv2**, a pretrained tabular foundation model, on five clinical
risk-prediction tasks from the UCI repository.

**[Read the full report](report/draft.pdf)**

## Setup of the study

| Stage | Dataset | Predicts |
|---|---|---|
| Community screening | CDC Diabetes Health Indicators | diabetes or prediabetes |
| Acute event | Myocardial Infarction Complications | death after a heart attack |
| Critical care | SUPPORT2 | in-hospital death |
| Emergency triage | Sepsis Survival | survival |
| After discharge | Diabetes 130-US Hospitals | readmission within 30 days |

Classifiers: random forest, XGBoost, LightGBM, RBF SVM, kNN, logistic regression, MLP (all tuned by
cross-validation) and TabICLv2 (untuned). Splits of 20/80, 50/50 and 80/20 with three repeats give
360 runs.

## Findings

### TabICLv2 ranked first on average at every split

Mean accuracy ranks were 2.1, 1.6 and 1.8 of 8, and it had the highest ROC AUC on all five datasets
at every split. Neighboring ranks often reflect very small differences.

![Average accuracy rank by training split](report_assets/figures/fig2_average_rank.png)

### Its clear accuracy win was on one dataset

On the heart attack data it reached 0.909 test accuracy at the 80% split, against 0.878 for the next
best. On sepsis and readmission, every model stayed within 0.001 of always guessing the common class.

![Test accuracy at the 80% split](report_assets/figures/fig1_heatmap_80.png)

### More data helped ranking quality more than accuracy

AUC was higher at 80% than at 20% training data in 38 of 40 classifier and dataset pairs; accuracy
was higher in 26.

![Accuracy against training fraction](report_assets/figures/fig3_accuracy_vs_split.png)

### Better AUC came at a high prediction cost

On the full CDC data (fixed 50,000-patient test set, means of three repeats):

| Model | Training rows | ROC AUC | Prediction time |
|---|--:|--:|--:|
| TabICLv2 | 10,000 | 0.824 | 226 s |
| Random forest | 203,680 | 0.821 | 0.36 s |
| XGBoost (GPU) | 203,680 | 0.820 | 0.02 s |

TabICLv2 exceeded the 30-minute limit at 50,000 training rows (one attempt) on an 11 GB GTX 1080 Ti.
The tree models used fixed settings at every size, so tuning could narrow the gap.

![Scaling results](report_assets/figures/fig5_scaling.png)

### High accuracy can hide almost total failure

On readmission, using the three classifiers with the best average rank, the 0.5 threshold missed about 99% of
readmissions. Flagging the highest-risk 11% or so still missed about 75%. AUC was lower for African
American patients (0.617 to 0.626) than for Caucasian patients (0.662 to 0.674). These differences are
descriptive; significance and causes were not studied.

![Subgroup results on readmission](report_assets/figures/fig7_fairness.png)

## Limitations

Three repeats, one older GPU, subsampled data for three datasets, an 8,000-row cap for the SVM, TabPFN
dropped because of runtime, and no external validation. None of this shows a model is ready for
clinical use. See section 4.8 of the report.

## Repository layout

| Path | Purpose |
|---|---|
| `notebooks/benchmark.ipynb` | Main experiments; writes the pipeline source and runs it |
| `notebooks/benchmark_executed.ipynb` | Copy run on DataHub, with saved outputs |
| `src/scaling.py` | Scaling study, run from a terminal; same code as Section 8 of the notebook |
| `src/report.py` | Figures and tables from saved results |
| `src/fairness.py` | Subgroup metrics from saved predictions |
| `datahub_results/` | Configuration, results and logs behind the report |
| `data/processed/` | Prepared Diabetes 130-US data and splits |
| `report/` | Report source, build script and PDF |
| `report_assets/` | Generated figures and tables |

## Reproducing

Experiments used Python 3.11 on UCSD DataHub (GTX 1080 Ti).

    pip install -r requirements.txt

Open `notebooks/benchmark.ipynb` and run the sections in order. It creates `~/tabular-benchmark` with
its own virtual environment. The full grid and scaling study start only when `RUN_FULL_GRID` or
`RUN_SCALING` is set to `True`. Data is downloaded from UCI, and finished runs are cached. TabPFN
appears in the configuration but is not part of the report.

The reported scaling study was started from a terminal in that folder:

    .venv/bin/python src/scaling.py all

To rebuild figures, tables and the report (the report needs pandoc and tectonic):

    python src/report.py
    python src/fairness.py
    python report/build_report.py

## AI use

Claude Code (Anthropic) was used extensively for code, analysis, figures and drafting. See the AI Use
Statement in the report.
