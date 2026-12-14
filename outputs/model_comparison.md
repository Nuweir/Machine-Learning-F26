# Model comparison

All models are trained on the same training split and evaluated on
the same validation/test splits created by `src.data.loader`.
The preprocessing pipeline is fitted on the training split only.

## Classification

### Validation split

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy (majority) | 0.6979 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3021 |
| Logistic Regression (base) | 0.7255 | 0.5774 | 0.3415 | 0.4292 | 0.7810 | 0.5582 |
| Logistic Regression (extended) | 0.7706 | 0.6661 | 0.4829 | 0.5599 | 0.8183 | 0.6474 |
| Decision Tree | 0.7280 | 0.5501 | 0.5478 | 0.5490 | 0.6784 | 0.4407 |

## Regression

### Validation split

| model | mae | rmse | r2 |
| --- | --- | --- | --- |
| Dummy (mean) | 30.2283 | 39.1502 | -0.0000 |
| Linear Regression (base) | 17.4561 | 23.5551 | 0.6380 |
| Linear Regression (extended) | 17.4543 | 23.5525 | 0.6381 |
| Random Forest (base) | 8.2564 | 15.0694 | 0.8518 |

## Clustering

### Full split

| model | silhouette | davies_bouldin | min_cluster_size | inertia |
| --- | --- | --- | --- | --- |
| KMeans (k=2) | 0.1660 | 2.1800 | 17176 | 152171.3348 |
| KMeans (k=3) | 0.1575 | 1.8394 | 12983 | 131184.3212 |
| KMeans (k=4) | 0.1549 | 1.7008 | 8645 | 119412.0391 |
| KMeans (k=5) | 0.1487 | 1.7330 | 6431 | 109743.6909 |
| KMeans (k=6) | 0.1615 | 1.7092 | 5190 | 103199.1989 |
| KMeans (k=7) | 0.1587 | 1.6758 | 2103 | 97172.9006 |
| KMeans (k=8) | 0.1582 | 1.5914 | 2086 | 93017.8351 |
| Agglomerative (k=3) | 0.1091 | 2.2553 | 655 |  |
| DBSCAN | -0.1085 | 1.4959 | 4 |  |
