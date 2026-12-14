# Task B — Classification Tuning & Evaluation

- **Feature set:** `base` (zero post-booking leakage)
- **CV protocol:** 5-fold StratifiedKFold (`random_state=42`)
- **Optimization metric:** `roc_auc`
- **Selection criterion:** Highest validation ROC-AUC (F1-score tie-breaker)
- **Selected model:** **Decision Tree** (`artifacts\best_classification_model.joblib`)

## Validation Split (Baseline vs Tuned)

| model | variant | cv_roc_auc_mean | cv_roc_auc_std | accuracy | precision | recall | f1 | roc_auc | pr_auc | train_time_sec | best_params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | baseline | 0.7773 | 0.0028 | 0.7255 | 0.5774 | 0.3415 | 0.4292 | 0.7810 | 0.5582 | 4.74s | default |
| Logistic Regression | tuned | 0.7789 | 0.0025 | 0.6921 | 0.4938 | 0.7604 | 0.5988 | 0.7824 | 0.5442 | 27.57s | {"C": 0.5, "class_weight": "balanced", "solver": "liblinear"} |
| Decision Tree | baseline | 0.6806 | 0.0032 | 0.7280 | 0.5501 | 0.5478 | 0.5490 | 0.6784 | 0.4407 | 1.48s | default |
| Decision Tree | tuned | 0.8155 | 0.0032 | 0.7571 | 0.6278 | 0.4813 | 0.5449 | 0.8085 | 0.6249 | 16.60s | {"class_weight": null, "criterion": "gini", "max_depth": 15, "min_samples_leaf": 5, "min_samples_split": 50} |
| KNN | baseline | 0.7538 | 0.0037 | 0.7321 | 0.5646 | 0.4942 | 0.5271 | 0.7600 | 0.5377 | 2.28s | default |
| KNN | tuned | 0.7952 | 0.0062 | 0.7569 | 0.6491 | 0.4255 | 0.5141 | 0.7943 | 0.6170 | 65.17s | {"n_neighbors": 51, "p": 1, "weights": "distance"} |

## Held-Out Test Split (One-Time Final Evaluation)

| model | variant | cv_roc_auc_mean | cv_roc_auc_std | accuracy | precision | recall | f1 | roc_auc | pr_auc | train_time_sec | best_params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | baseline | 0.7773 | 0.0028 | 0.7219 | 0.5664 | 0.3371 | 0.4226 | 0.7777 | 0.5543 | 4.74s | default |
| Logistic Regression | tuned | 0.7789 | 0.0025 | 0.6999 | 0.5021 | 0.7636 | 0.6058 | 0.7790 | 0.5387 | 27.57s | {"C": 0.5, "class_weight": "balanced", "solver": "liblinear"} |
| Decision Tree | baseline | 0.6806 | 0.0032 | 0.7352 | 0.5611 | 0.5660 | 0.5635 | 0.6884 | 0.4509 | 1.48s | default |
| Decision Tree | tuned | 0.8155 | 0.0032 | 0.7551 | 0.6210 | 0.4848 | 0.5445 | 0.8166 | 0.6333 | 16.60s | {"class_weight": null, "criterion": "gini", "max_depth": 15, "min_samples_leaf": 5, "min_samples_split": 50} |
| KNN | baseline | 0.7538 | 0.0037 | 0.7280 | 0.5570 | 0.4856 | 0.5189 | 0.7501 | 0.5294 | 2.28s | default |
| KNN | tuned | 0.7952 | 0.0062 | 0.7485 | 0.6314 | 0.4020 | 0.4912 | 0.7970 | 0.6036 | 65.17s | {"n_neighbors": 51, "p": 1, "weights": "distance"} |

## Leakage Sensitivity Check (Logistic Regression: Base vs Extended)

| feature_set | val_roc_auc | val_f1 | test_roc_auc | test_f1 |
| --- | --- | --- | --- | --- |
| Base (deployed protocol) | 0.7810 | 0.4292 | 0.7777 | 0.4226 |
| Extended (+JUDGMENT_COLUMNS) | 0.8183 | 0.5599 | 0.8191 | 0.5546 |
