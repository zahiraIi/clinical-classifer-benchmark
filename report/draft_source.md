---
title: "Do Classic Classifiers Still Win Across the Patient Journey? Benchmarking 2006-Era Methods Against a 2026 Tabular Foundation Model on Clinical Risk Prediction"
author: "Zahir Ali, COGS 118A, Fall 2026"
---

# Abstract

Caruana and Niculescu-Mizil (2006) found that tree ensembles, especially boosted trees and random forests, were the strongest of the classifiers then in common use. I revisit that comparison on five clinical risk-prediction datasets from the UCI repository, chosen to follow a patient from community screening to hospital readmission. I compare seven tuned classifiers (random forest, XGBoost, LightGBM, RBF-kernel SVM, k-nearest neighbors, logistic regression and a multi-layer perceptron) with TabICLv2, a pretrained tabular foundation model used without tuning. Each classifier is evaluated at 20/80, 50/50 and 80/20 train/test splits with three repeats, for 360 runs in total. TabICLv2 had the best average accuracy rank at every split (2.1, 1.6 and 1.8 of 8) and the best ROC AUC on all five datasets at every split. Its largest advantage was on the smallest dataset (0.909 versus 0.878 test accuracy for the next best method at the 80% split). Among the tuned methods, tree ensembles were generally strong, broadly consistent with the 2006 study, and kNN was weak. Most accuracy differences were small, and on two heavily imbalanced datasets no model meaningfully improved on predicting the majority class, even though ranking quality (AUC) was above chance. I therefore read the accuracy rankings together with AUC, balanced accuracy and calibration. In a scaling experiment on the full CDC data, TabICLv2 trained on 10,000 rows reached a higher AUC (0.824) than random forest (0.821) and XGBoost (0.820) trained on all 203,680 rows with fixed settings, but needed 226 seconds to score 50,000 patients, against under half a second for the tree models, and exceeded my 30-minute limit at 50,000 training rows.

# 1. Introduction

Large empirical comparisons are useful because no classifier is best on every problem. Caruana and Niculescu-Mizil (hereafter CNM06) compared supervised learners on eleven binary problems and several performance metrics [1]. After probability calibration, boosted trees performed best overall, with random forests close behind, while logistic regression, decision trees and naive Bayes trailed. They also stressed that performance varied considerably across problems and metrics. A follow-up study examined high-dimensional data [2].

Two things have changed since then. Gradient boosting libraries such as XGBoost [3] and LightGBM [4] have become standard, and *tabular foundation models* have appeared. These are networks pretrained on large collections of synthetic tables that classify a new table by reading its labeled rows as context, with no training in the usual sense [5, 6, 7]. Tree-based models have historically been hard to beat on tabular data [8], so it is worth testing whether that still holds.

I ask four questions:

1. How do classic classifiers and a tabular foundation model rank on clinical risk-prediction tasks?
2. How much does each method improve as the training fraction grows from 20% to 80%?
3. What does accuracy hide on imbalanced clinical data, including differences between patient subgroups?
4. What does a foundation model cost in time and memory as the training set grows?

My interest in this topic is partly personal. I have family in Bangladesh who work in healthcare, and I originally wanted to build this project on data from there. I did not end up with a suitable dataset for this project, so I used public datasets from the UCI repository instead. None of them was collected in Bangladesh.

The five datasets are arranged as stages of a patient journey: community screening (diabetes status), an acute event (death after myocardial infarction), critical care (in-hospital death), emergency triage (sepsis survival) and after discharge (30-day readmission).

# 2. Data and Problem Description

All tasks are binary classification, and all datasets come from the UCI Machine Learning Repository [9, 10, 11, 12, 13]. Table 1 summarizes them as used here.

{{TABLE_DATA}}

: Table 1. Datasets after cleaning and subsampling. "Majority" is the accuracy of always predicting the more common class.

**Subsampling.** To keep a large tuned grid feasible on a single GPU, CDC Diabetes (253,680 rows) and Sepsis Survival (110,204 rows in the primary cohort) were reduced to stratified samples of 20,000. Diabetes 130-US was reduced to about 20,000 encounters by sampling whole patients. All samples use a fixed seed.

**Label definitions.** Myocardial infarction (MI): the multi-class lethal-outcome variable was merged into death versus survival. SUPPORT2: death in hospital [14]. Sepsis: death versus survival, excluding the separate 137-patient validation cohort [15]. Diabetes 130-US: readmission within 30 days versus later or no readmission [16].

**Preventing target leakage.** A model should only see information that would be available when the prediction is made.

* *MI* [17]: the prediction time is hospital admission. All other outcome columns and nine variables recording pain relapse and painkiller use on days 1 to 3 were removed. Their *missingness* alone revealed the outcome: when the day-2 pain-relapse variable was missing, 96.3% of patients died, compared with 10.5% when it was recorded.
* *SUPPORT2*: I use information available by day 3. I removed other outcome columns, cost variables, previous model survival estimates (one reached an AUC of 0.84 by itself), do-not-resuscitate and length-of-stay related columns, and one activities-of-daily-living score that was 62% missing and strongly associated with the outcome through its missingness. Physiology and severity scores such as the APACHE III score were kept.
* *Diabetes 130-US*: I removed 2,423 encounters ending in death or hospice, who cannot be readmitted in the ordinary sense, and split by patient so that no patient appears in both training and test data.

**Preprocessing.** Numeric features were median-imputed. Categorical features received an explicit "missing" level and were one-hot encoded, with levels below 1% frequency grouped together. Features were standardized for SVM, kNN, logistic regression and the MLP. I fitted every preprocessing step on the training rows of the current fold only. TabICLv2 received the raw features, since it handles categories and missing values itself; columns that were constant in its fitting rows were dropped.

# 3. Method

## 3.1 Classifiers and hyperparameter search

Table 2 lists the classifiers and search grids. Six belong to families studied or closely related to those in CNM06; LightGBM is a second boosting implementation and is not counted as a different classifier type. TabICLv2 is the modern comparison.

| Classifier | Implementation | Search grid | Settings |
|:--|:--|:----------|--:|
| Random forest [18] | scikit-learn | max features {sqrt, 0.2, 0.5}; min. leaf size {1, 5, 20}; trees {200, 500} | 18 |
| XGBoost [3] | XGBoost, GPU | depth {3, 6, 9}; learning rate {0.03, 0.1, 0.3}; subsample {0.7, 1.0}; rounds {25, 50, 100, 200, 400, 800} | 108 |
| LightGBM [4] | LightGBM | leaves {7, 31, 63}; learning rate {0.03, 0.1}; bagging fraction {0.7, 1.0}; rounds {25 to 800, as above} | 72 |
| SVM (RBF) [19] | scikit-learn | C {0.1, 1, 10, 100}; gamma {0.0001, 0.001, 0.01, 0.1} | 16 |
| kNN [20] | scikit-learn | k {1, 3, 5, 11, 21, 51, 101, 201}; uniform or distance weights | 16 |
| Logistic regression | scikit-learn, liblinear | C {0.0001 to 100, powers of 10}; L1 or L2 penalty | 14 |
| MLP | PyTorch, GPU | layers {1, 2, 3}; width {64, 256}; learning rate {0.0003, 0.003}; weight decay {0, 0.01} | 24 |
| TabICLv2 [6] | tabicl 2.2.0, GPU | default settings, no tuning | 1 |

: Table 2. Classifiers and hyperparameter grids.

## 3.2 Evaluation protocol

For each dataset and each training fraction (20%, 50%, 80%) I drew three stratified train/test splits (seeds 42, 43, 44). Tuned classifiers used 5-fold stratified cross-validation on the training portion only (3-fold for SVM), grouped by patient for Diabetes 130-US. I refitted the setting with the highest mean validation accuracy on the full training portion and evaluated it once on the test portion. When settings tied, I chose the first one in grid order.

Implementation details:

* The SVM was trained on at most 8,000 rows (a stratified subsample) because kernel SVM training time grows quickly with sample size. This affects the 50% and 80% splits of three datasets.
* The MLP used ReLU layers, the AdamW optimizer, at most 60 epochs and early stopping (patience 8) on a seventh of each fold's training rows. The final model was trained for the average best epoch.
* TabICLv2 is not tuned, so its "validation" accuracy comes from a single 20% holdout of the training portion (at most 2,000 rows), and its training accuracy is measured on at most 2,000 training rows. It ran in full 32-bit precision.

## 3.3 Metrics

Following the course requirements, accuracy is the primary metric. Because positive rates range from 7% to 26%, I also report ROC AUC (ranking quality), balanced accuracy (the mean of the two class-wise recalls), Brier score and calibration curves (probability quality). SVM probabilities come from Platt scaling [21] fitted on held-out training folds; SVM class labels and AUC use the raw margin. Average rank is computed by ranking the eight classifiers within each dataset by mean test accuracy (ties share the average rank) and averaging over datasets.

## 3.4 Implementation checks and computing environment

Before the main experiments, I gave each model weak regularization and trained it on the 340 rows of the MI 20% split, where the majority baseline is 0.841. All reached at least 0.988 training accuracy, showing that each implementation can fit its training data. Experiments ran on UCSD DataHub (NVIDIA GTX 1080 Ti, 8 CPU cores, 16 GB RAM) with Python 3.11, scikit-learn 1.9.1 [22], XGBoost 3.2.0, LightGBM 4.7.0, PyTorch 2.14.0 and tabicl 2.2.0. The recorded run time of the 360 runs totals about 6.0 hours.

# 4. Experiments and Results

## 4.1 Comparison of classifiers

Figures 1 to 3 show mean test accuracy for each dataset and split, and Figure 4 summarizes average ranks. Appendix A gives training, validation and test accuracy for every combination, with the selected hyperparameters.

![Figure 1. Mean test accuracy, 20% training split.](../report_assets/figures/fig1_heatmap_20.png){width=6.3in}

![Figure 2. Mean test accuracy, 50% training split.](../report_assets/figures/fig1_heatmap_50.png){width=6.3in}

![Figure 3. Mean test accuracy, 80% training split.](../report_assets/figures/fig1_heatmap_80.png){width=6.3in}

![Figure 4. Average accuracy rank across the five datasets (1 is best).](../report_assets/figures/fig2_average_rank.png){width=6.5in}

{{TABLE_ACC80}}

: Table 3. Test accuracy at the 80% split (mean ± standard deviation over three repeats).

**TabICLv2 ranked first on average at all three splits**, with mean ranks of 2.1, 1.6 and 1.8. LightGBM was the best tuned method at 50% and 80% (3.3 and 3.0), and random forest at 20% (3.3). kNN was last at 50% and 80%, and next to last at 20%.

The size of these gaps depends strongly on the dataset:

* On **MI**, TabICLv2 led clearly: at the 80% split it reached 0.909, compared with 0.878 for XGBoost and LightGBM, and its AUC was 0.922 compared with at most 0.873 for any other model.
* On **SUPPORT2**, the seven methods other than kNN were close (0.818 to 0.827 at 80%), with differences within one standard deviation of each other. kNN was lower (0.799).
* On **CDC Diabetes**, all methods fell between 0.860 and 0.865 at 80%, all within 0.005 of the 0.861 majority baseline.
* On **Sepsis** and **Diabetes 130-US**, every model was within 0.001 of the majority baseline. Ranks on these two datasets therefore carry little information.

Because ranks magnify tiny differences, and I have only three repeats, I do not claim that neighboring ranks differ significantly.

## 4.2 Beyond accuracy

{{TABLE_AUC80}}

: Table 4. Test ROC AUC at the 80% split.

AUC separates the models more clearly (Table 4). TabICLv2 had the highest AUC on every dataset at every split. SVM and kNN had the lowest average AUC at all three splits. On Sepsis and Diabetes 130-US the best AUCs were about 0.71 and 0.67: the models could order patients by risk better than chance, but predicted risk rarely exceeded 0.5, so almost everyone was labeled negative. Balanced accuracy was accordingly about 0.50 on both datasets, compared with up to 0.75 on MI at the 80% split.

![Figure 5. Calibration curves at the 80% split, pooled over three repeats.](../report_assets/figures/fig_calibration.png){width=6.3in}

Most models were reasonably well calibrated on CDC, SUPPORT2 and Diabetes 130-US (Figure 5), with SVM on CDC an exception. The clearest failure is logistic regression on Sepsis, whose predicted probabilities clustered between 0.35 and 0.40 while the observed rate was far lower (Brier score 0.161, compared with about 0.066 to 0.070 for the others). This comes from the tuning rule rather than from logistic regression itself: all its Sepsis settings tied on validation accuracy, so the first grid value, the strongest regularization (C = 0.0001), was selected. SVM and MLP also tied across all settings on this dataset, and SVM AUC there was low and unstable (0.53 ± 0.11). Accuracy is a poor tuning criterion when every setting predicts the majority class.

## 4.3 Effect of training set size

![Figure 6. Test accuracy against training fraction. Dashed lines show the majority baseline. Vertical scales differ between panels.](../report_assets/figures/fig3_accuracy_vs_split.png){width=6.5in}

| Classifier | 20% train | 50% train | 80% train |
|:--|--:|--:|--:|
{{ROWS_SPLIT}}

: Table 5. Test accuracy averaged over the five datasets.

Averaged over datasets, every classifier improved from 20% to 50% training data, but results from 50% to 80% were mostly flat (Table 5). Across the 40 classifier and dataset pairs, test accuracy was higher at 80% than at 20% in 26 of them. Excluding Sepsis and Diabetes 130-US, where accuracy is pinned at the baseline, the count is 17 of 24. The average change from 20% to 80% was +0.010 on MI, +0.007 on SUPPORT2 and essentially zero on CDC. TabICLv2 (+0.023), XGBoost (+0.022) and LightGBM (+0.020) gained most on MI, while random forest declined slightly there (-0.007).

AUC shows the expected "more data helps" trend much more consistently: it was higher at 80% than at 20% in 38 of 40 pairs, with the largest average gain on MI (+0.052). Two caveats apply. A smaller test set at the 80% split makes its estimates noisier, and the SVM's 8,000-row cap limits how much extra data it receives on the larger datasets.

## 4.4 Hyperparameter sensitivity and overfitting

![Figure 7a. Cross-validation training (left) and validation (right) accuracy by hyperparameter for the tree ensembles, SUPPORT2, 80% split.](../report_assets/figures/fig4a_cv_trees.png){width=6.5in}

![Figure 7b. The same for SVM, kNN, logistic regression and the MLP.](../report_assets/figures/fig4b_cv_others.png){width=6.5in}

Figures 7a and 7b show how training and validation accuracy respond to hyperparameters. SVM was highly sensitive: its validation accuracy ranged from 0.741 (the majority rate) to 0.821 depending on C and gamma. Logistic regression fell to the majority rate only under the strongest L1 penalty (C = 0.0001), and lost a smaller amount under strong L2. For boosting, more rounds at a high learning rate pushed training accuracy to 1.0 while validation accuracy fell (XGBoost: 0.822 at best, 0.799 at 800 rounds with rate 0.3). Random forest validation accuracy was nearly constant (0.820 to 0.822) even though training accuracy varied from 0.85 to 1.00. For kNN, validation accuracy peaked at k = 21.

![Figure 8. Training and test accuracy at the 80% split.](../report_assets/figures/fig6_train_vs_test.png){width=6.5in}

Averaged over all datasets and splits, the gap between training and test accuracy was largest for random forest (0.060), then TabICLv2 (0.043), XGBoost (0.037), LightGBM (0.034), kNN (0.027), MLP (0.018), SVM (0.012) and logistic regression (0.006) (Figure 8). A large gap did not by itself imply weak test performance. Selected hyperparameters often changed between repeats (Appendix A), consistent with many settings having nearly identical validation accuracy.

## 4.5 Subgroup differences on readmission

I compared the three classifiers with the best average rank at the 80% split (TabICLv2, LightGBM, MLP) across race, gender and age on Diabetes 130-US, using the saved test predictions. At the usual 0.5 threshold the models missed about 99% of readmissions overall, which makes false negative rates uninformative. I therefore added a second rule: flag the highest-risk share of test patients equal to the training readmission rate (about 11%). This still missed about 75% of readmissions.

![Figure 9. Subgroup results at the 80% split. Groups averaging fewer than 30 positive test cases are not plotted.](../report_assets/figures/fig7_fairness.png){width=6.5in}

| Group | Mean test n | Mean positives | AUC range over three classifiers |
|:--|--:|--:|:-:|
{{ROWS_FAIR}}

: Table 6. Subgroup sizes and AUC (minimum to maximum across the three classifiers).

AUC was lower for African American patients than for Caucasian patients in all three models (Table 6), and somewhat higher for ages 40 to 59 than for older groups. Gender differences were small. False negative rates under the top-risk rule did not differ in a consistent direction between African American and Caucasian patients across models. Asian, Hispanic, other or missing race, and patients under 40 had too few positive cases to interpret. These are descriptive differences from three repeats; I did not test their significance, investigate causes or apply any fairness intervention.

## 4.6 Scaling to the full CDC data

To measure cost as data grows, I used all 253,680 CDC rows with one fixed stratified test set of 50,000. Training sets of 1,000 to 100,000 rows, and all 203,680 remaining rows, were drawn three times each. I compared XGBoost on GPU and CPU, random forest on CPU and TabICLv2 on GPU. XGBoost (depth 3, learning rate 0.03, 100 rounds) and random forest (square-root features, minimum leaf 5, 200 trees) used settings held fixed across sizes. Each measurement ran in its own process with a 30-minute limit, and TabICLv2 predicted in blocks of 2,000 rows.

![Figure 10. Scaling on the full CDC data: means over three repeats, with bars from the smallest to the largest repeat. Note the logarithmic time axes.](../report_assets/figures/fig5_scaling.png){width=6.5in}

| Training rows | AUC RF | AUC XGB | AUC TabICLv2 | Predict RF (s) | Predict XGB (s) | Predict TabICLv2 (s) | TabICLv2 GPU (GiB) |
|--:|--:|--:|--:|--:|--:|--:|--:|
{{ROWS_SCALE}}

: Table 7. Scaling results (means over three repeats; XGB is the GPU run; n/a means not completed). Prediction time is for all 50,000 test rows.

**Predictive quality.** At every size it completed, TabICLv2 had the highest mean AUC. Its advantage over the better tree model was about 0.012 at 1,000 rows and about 0.007 from 5,000 to 25,000 rows. With 10,000 rows, each of its three repeats scored above every random forest and XGBoost repeat trained on all 203,680 rows. XGBoost improved little beyond 25,000 rows, while random forest kept improving slowly. Accuracy hardly moved: all means lay between 0.8608 and 0.8656, against a majority baseline of 0.8607.

**Cost.** TabICLv2 took about 32, 100, 226 and 965 seconds to score the test set at 1,000, 5,000, 10,000 and 25,000 training rows, because it processes the training rows as context at prediction time. XGBoost predicted in under 0.1 seconds and random forest in under 0.4 seconds at every size. Peak GPU memory for TabICLv2 rose from 2.2 to 10.8 GiB on an 11 GiB card, with allocation warnings at the larger sizes. Its 50,000-row run exceeded the time limit, so that size and larger ones are recorded as not completed; this is a limit of my setup, not of the method in general. XGBoost used about 0.2 GiB and trained in under one second at every size. At this scale the GPU gave it little benefit: CPU training was faster up to 100,000 rows and slower only on the full data. Random forest training grew from 0.8 to 5.2 seconds.

**Reading the result.** Here the foundation model is most attractive when labeled data are limited and predictions are few or not urgent. For scoring large populations, the tree models give slightly lower AUC at a very small fraction of the time. The tree settings were not re-tuned at each size, so larger tuned models might narrow the gap.

## 4.7 Comparison with CNM06

My results agree with CNM06 in several ways: tree ensembles were among the strongest tuned methods, the MLP was competitive, kNN was mediocre (though its accuracy was often close to the others), performance varied considerably across problems, and no tuned method won everywhere. They differ in that logistic regression, one of the weakest methods in CNM06, was competitive on several datasets, and random forest slipped from second at 20% to sixth at 80% in average rank, with differences of only a few thousandths of accuracy on most datasets. A direct comparison is limited: CNM06 used different datasets, a fixed training size of 5,000, several metrics and calibrated probabilities, whereas I rank by accuracy. The newer foundation model ranked above all the 2006-era methods on average.

## 4.8 Limitations

**Computing resources.** All experiments ran on one DataHub server with a GTX 1080 Ti (11 GiB of GPU memory), 8 CPU cores and 16 GB of RAM, and this shaped the design:

* CDC Diabetes, Sepsis Survival and Diabetes 130-US were subsampled for the main experiments, and the SVM was capped at 8,000 training rows.
* TabPFN v2 [5] was planned but dropped because of its runtime on this GPU. Its three pilot runs are excluded.
* GPU memory was a recurring problem for TabICLv2. It peaked at 10.3 GiB in the main experiments and 10.8 GiB in the scaling study, with repeated allocation warnings. All 45 main runs still completed, but its first 50,000-row scaling run exceeded the 30-minute limit. That limit was observed in a single attempt.
* TabICLv2 ran in full 32-bit precision, and its training accuracy was measured on at most 2,000 rows.
* The server restarted once during the main experiments. I resumed from saved results, so run times are only approximate. All timings are specific to this hardware.

**Experimental design.**

* Three repeats are too few for reliable significance testing, and many gaps are smaller than their standard deviations.
* Two datasets are so imbalanced that accuracy cannot separate the models. Tuning on AUC or log loss would likely be more informative.
* TabICLv2 was not tuned and used a different validation estimate, so its training and validation columns are not directly comparable with the others.
* Liblinear logistic regression reported convergence warnings for some settings.
* The scaling study uses one dataset and fixed tree settings. Those settings were selected on a 20,000-row sample of the same CDC data, which may overlap the scaling test set.

**Data and scope.** All datasets are public and retrospective, and some are old (Diabetes 130-US covers 1999-2008). I did no external validation, and none of the data comes from Bangladesh, so the results should not be assumed to hold for patients there. Nothing here shows that a model is ready for clinical use.

# 5. Conclusion

On five clinical datasets, an untuned tabular foundation model, TabICLv2, achieved the best average accuracy rank at every training fraction and the best AUC everywhere, with a clear accuracy advantage mainly on the small, feature-rich MI dataset. Elsewhere, differences between well-tuned classifiers were small. Among tuned methods, the broad 2006 picture of strong tree ensembles largely holds. More training data generally improved AUC but accuracy only modestly. On the full CDC data, TabICLv2's AUC advantage came with prediction times at least 300 times longer than those of the tree models, so the better choice depends on how many predictions are needed and how quickly. The most practical lesson is that the evaluation metric matters as much as the classifier: on imbalanced outcomes such as readmission, a model with high accuracy can miss almost every positive patient. Useful next steps include tuning on ranking or probability metrics, choosing decision thresholds from clinical costs, more repeats, and external validation.

# Bonus Points

* **More classifiers and datasets:** eight classifiers (seven distinct types, counting boosting once) on five datasets, compared with the required three on three; 360 final runs and 12,060 recorded cross-validation results.
* **Recent method:** a 2026 tabular foundation model [6] compared directly with classic methods.
* **Data preparation:** per-dataset leakage audit with evidence, patient-grouped splitting, and fold-wise preprocessing.
* **Additional analyses:** AUC, balanced accuracy, Brier score and calibration, and subgroup comparisons on readmission.
* **Scaling study:** accuracy, AUC, time and GPU memory from 1,000 to 203,680 training rows, including where TabICLv2 reached my time limit.

# AI Use Statement

Claude Code (Anthropic), running Claude models (Claude Sonnet 5.5, Claude Opus 5.5 and Claude Haiku 5.5), was used extensively. It wrote the experiment notebook and analysis code, inspected the datasets and proposed cleaning and leakage rules, helped debug the computing environment, generated the figures and tables, looked up reference details, produced an initial draft of this report and ran an automated check of the text. I ran the experiments on DataHub and made decisions on the study design, including data subsampling, exclusions and dropping TabPFN. I reviewed the results, ensured that the data was properly cleaned and that the right rows and columns were omitted to prevent models from learning outcome information they should not have access to, and drafted the final version of this report by revising and refining the initial draft against the finalized results.

# References

[1] R. Caruana and A. Niculescu-Mizil. An empirical comparison of supervised learning algorithms. *Proc. 23rd International Conference on Machine Learning (ICML)*, pp. 161-168, 2006. doi:10.1145/1143844.1143865.

[2] R. Caruana, N. Karampatziakis and A. Yessenalina. An empirical evaluation of supervised learning in high dimensions. *Proc. 25th ICML*, pp. 96-103, 2008. doi:10.1145/1390156.1390169.

[3] T. Chen and C. Guestrin. XGBoost: A scalable tree boosting system. *Proc. 22nd ACM SIGKDD*, pp. 785-794, 2016. doi:10.1145/2939672.2939785.

[4] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye and T.-Y. Liu. LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*, 2017.

[5] N. Hollmann, S. Müller, L. Purucker, A. Krishnakumar, M. Körfer, S. B. Hoo, R. T. Schirrmeister and F. Hutter. Accurate predictions on small data with a tabular foundation model. *Nature*, 637:319-326, 2025. doi:10.1038/s41586-024-08328-6.

[6] J. Qu, D. Holzmüller, G. Varoquaux and M. Le Morvan. TabICLv2: A better, faster, scalable, and open tabular foundation model. *Proc. 43rd ICML*, PMLR 306:102477-102555, 2026. arXiv:2602.11139.

[7] J. Qu, D. Holzmüller, G. Varoquaux and M. Le Morvan. TabICL: A tabular foundation model for in-context learning on large data. *Proc. 42nd ICML*, PMLR 267:50817-50847, 2025.

[8] L. Grinsztajn, E. Oyallon and G. Varoquaux. Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track*, 2022.

[9] CDC Diabetes Health Indicators. UCI Machine Learning Repository. doi:10.24432/C53919.

[10] Myocardial Infarction Complications. UCI Machine Learning Repository. doi:10.24432/C53P5M.

[11] SUPPORT2. UCI Machine Learning Repository, dataset 880. doi:10.3886/ICPSR02957.v2.

[12] Sepsis Survival Minimal Clinical Records. UCI Machine Learning Repository. doi:10.24432/C53C8N.

[13] Diabetes 130-US Hospitals for Years 1999-2008. UCI Machine Learning Repository. doi:10.24432/C5230J.

[14] W. A. Knaus, F. E. Harrell, J. Lynn et al. The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine*, 122(3):191-203, 1995.

[15] D. Chicco and G. Jurman. Survival prediction of patients with sepsis from age, sex, and septic episode number alone. *Scientific Reports*, 10:17156, 2020. doi:10.1038/s41598-020-73558-3.

[16] B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios and J. N. Clore. Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014:781670, 2014. doi:10.1155/2014/781670.

[17] S. E. Golovenkin, J. Bac, A. Chervov, E. M. Mirkes, Y. V. Orlova, E. Barillot, A. N. Gorban and A. Zinovyev. Trajectories, bifurcations, and pseudo-time in large clinical datasets: Applications to myocardial infarction and diabetes data. *GigaScience*, 9(11):giaa128, 2020. doi:10.1093/gigascience/giaa128.

[18] L. Breiman. Random forests. *Machine Learning*, 45:5-32, 2001.

[19] C. Cortes and V. Vapnik. Support-vector networks. *Machine Learning*, 20:273-297, 1995.

[20] T. Cover and P. Hart. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1):21-27, 1967.

[21] J. Platt. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 1999.

[22] F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12:2825-2830, 2011.

# Appendix A. Full results

Each table gives mean training, validation (cross-validation, or holdout for TabICLv2) and test accuracy over three repeats. "Selected setting" is the most frequently chosen hyperparameter setting, with the number of repeats that chose it. Abbreviations: mf = max features, leaf = minimum leaf size, trees = number of trees or boosting rounds, lr = learning rate, sub = row subsample, bag = bagging fraction, wd = weight decay.

{{APPENDIX}}
