# Model zoo: 40+ models under household-grouped 5-fold CV

- Configurations run: **52** (52 succeeded) across **13** algorithm families.
- Same folds (StratifiedGroupKFold on household, seed 42), same 32 features and preprocessing for every model.
- Best: **Stacking (LR, RF, LightGBM, CatBoost -> LR)**, AUROC 0.822 ± 0.013, AUPRC 0.402.
- **25 models are within 0.01 AUROC of the best** → model choice is not the bottleneck.
- Total runtime: 372 s with 6 parallel workers.

| Rank | Model | Family | AUROC (mean ± sd) | AUPRC | Brier | Seconds |
|---|---|---|---|---|---|---|
| 1 | Stacking (LR, RF, LightGBM, CatBoost -> LR) | Ensemble | 0.822 ± 0.013 | 0.402 | 0.0649 | 158.5 |
| 2 | Extra Trees | Bagging | 0.821 ± 0.014 | 0.401 | 0.0642 | 124.4 |
| 3 | Random Forest (balanced) | Bagging | 0.821 ± 0.014 | 0.398 | 0.1204 | 75.2 |
| 4 | Random Forest | Bagging | 0.821 ± 0.015 | 0.400 | 0.0643 | 71.6 |
| 5 | Extra Trees (balanced) | Bagging | 0.821 ± 0.015 | 0.400 | 0.1382 | 120.8 |
| 6 | Soft Voting (LR + LightGBM + CatBoost) | Ensemble | 0.820 ± 0.011 | 0.391 | 0.0645 | 36.9 |
| 7 | Calibrated Random Forest (isotonic) | Calibrated | 0.819 ± 0.015 | 0.394 | 0.0640 | 63.8 |
| 8 | Logistic Regression L1 | Linear | 0.817 ± 0.017 | 0.394 | 0.0649 | 3.3 |
| 9 | LightGBM | Boosting | 0.817 ± 0.008 | 0.389 | 0.0648 | 5.5 |
| 10 | Logistic Regression ElasticNet | Linear | 0.817 ± 0.017 | 0.395 | 0.0649 | 25.1 |
| 11 | Ridge Classifier CV | Linear | 0.817 ± 0.013 | 0.394 | n/a (scores) | 1.5 |
| 12 | Ridge Classifier | Linear | 0.817 ± 0.013 | 0.394 | n/a (scores) | 1.4 |
| 13 | Linear Discriminant Analysis | Discriminant | 0.817 ± 0.013 | 0.394 | 0.0739 | 2.0 |
| 14 | Logistic Regression CV | Linear | 0.817 ± 0.016 | 0.394 | 0.0649 | 12.8 |
| 15 | Linear SVM | Linear | 0.817 ± 0.014 | 0.394 | n/a (scores) | 3.0 |
| 16 | Gradient Boosting (sklearn) | Boosting | 0.816 ± 0.014 | 0.380 | 0.0652 | 102.7 |
| 17 | LightGBM (balanced) | Boosting | 0.816 ± 0.011 | 0.390 | 0.1361 | 5.8 |
| 18 | Logistic Regression (balanced) | Linear | 0.816 ± 0.019 | 0.392 | 0.1578 | 2.2 |
| 19 | Hist Gradient Boosting | Boosting | 0.816 ± 0.012 | 0.388 | 0.0647 | 5.8 |
| 20 | Calibrated Linear SVM | Calibrated | 0.816 ± 0.014 | 0.393 | 0.0653 | 4.4 |
| 21 | Logistic Regression | Linear | 0.815 ± 0.018 | 0.392 | 0.0651 | 2.3 |
| 22 | Linear SVM (balanced) | Linear | 0.815 ± 0.019 | 0.390 | n/a (scores) | 3.0 |
| 23 | Hist Gradient Boosting (balanced) | Boosting | 0.815 ± 0.012 | 0.385 | 0.1494 | 9.9 |
| 24 | SGD (log loss) | Linear | 0.813 ± 0.018 | 0.387 | 0.0654 | 2.2 |
| 25 | XGBoost | Boosting | 0.813 ± 0.009 | 0.376 | 0.0656 | 12.6 |
| 26 | AdaBoost | Boosting | 0.812 ± 0.017 | 0.387 | 0.1120 | 73.4 |
| 27 | CatBoost | Boosting | 0.812 ± 0.011 | 0.374 | 0.0656 | 35.5 |
| 28 | Bagging (trees) | Bagging | 0.810 ± 0.016 | 0.382 | 0.0650 | 93.3 |
| 29 | Quadratic Discriminant Analysis | Discriminant | 0.809 ± 0.019 | 0.372 | 0.1141 | 1.9 |
| 30 | XGBoost (weighted) | Boosting | 0.803 ± 0.011 | 0.375 | 0.1317 | 11.9 |
| 31 | CatBoost (balanced) | Boosting | 0.802 ± 0.012 | 0.374 | 0.1251 | 36.6 |
| 32 | Nearest Centroid | Distance | 0.802 ± 0.015 | 0.368 | 0.1508 | 1.3 |
| 33 | Complement Naive Bayes | Naive Bayes | 0.800 ± 0.020 | 0.382 | 0.1673 | 1.2 |
| 34 | Multinomial Naive Bayes | Naive Bayes | 0.800 ± 0.020 | 0.382 | 0.0858 | 1.4 |
| 35 | Neural Net MLP (32) | Neural net | 0.799 ± 0.021 | 0.363 | 0.0664 | 8.8 |
| 36 | SVM (RBF, balanced) | Kernel | 0.798 ± 0.016 | 0.307 | n/a (scores) | 141.9 |
| 37 | Neural Net MLP (64-32) | Neural net | 0.798 ± 0.027 | 0.370 | 0.0659 | 10.7 |
| 38 | k-Nearest Neighbors (k=75) | Distance | 0.797 ± 0.015 | 0.369 | 0.0660 | 3.4 |
| 39 | Gaussian Naive Bayes | Naive Bayes | 0.796 ± 0.025 | 0.345 | 0.1695 | 1.4 |
| 40 | SGD (modified Huber) | Linear | 0.791 ± 0.032 | 0.368 | 0.0683 | 4.6 |
| 41 | Bernoulli Naive Bayes | Naive Bayes | 0.788 ± 0.016 | 0.362 | 0.1236 | 1.4 |
| 42 | Label Spreading (kNN) | Semi-supervised | 0.786 ± 0.016 | 0.360 | 0.0668 | 8.4 |
| 43 | Decision Tree (balanced) | Tree | 0.770 ± 0.020 | 0.317 | 0.1678 | 2.0 |
| 44 | k-Nearest Neighbors (k=15) | Distance | 0.766 ± 0.016 | 0.326 | 0.0675 | 3.0 |
| 45 | Decision Tree (depth 5) | Tree | 0.764 ± 0.017 | 0.308 | 0.0677 | 2.0 |
| 46 | Extra Tree (single) | Tree | 0.761 ± 0.018 | 0.287 | 0.0698 | 1.3 |
| 47 | Nu-SVM | Kernel | 0.727 ± 0.011 | 0.298 | n/a (scores) | 92.1 |
| 48 | SVM (RBF kernel) | Kernel | 0.720 ± 0.011 | 0.347 | n/a (scores) | 76.9 |
| 49 | Perceptron | Linear | 0.705 ± 0.079 | 0.250 | n/a (scores) | 1.5 |
| 50 | Passive Aggressive | Linear | 0.702 ± 0.044 | 0.256 | n/a (scores) | 1.5 |
| 51 | SGD (hinge) | Linear | 0.683 ± 0.057 | 0.303 | n/a (scores) | 2.3 |
| 52 | Dummy (prior) | Reference | 0.500 ± 0.000 | 0.087 | 0.0794 | 1.0 |

Brier is shown only for models that output probabilities; score-only models (SVM, Ridge, Perceptron...) are ranked by AUROC/AUPRC on their decision scores.