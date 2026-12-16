# Advanced Machine Learning — Final Project

**Authors:** Alejandra Villegas and Francisco Javier Romero Santos  
**Institution:** ECE Paris — B3 Artificial Intelligence  
**Professor:** Prince Nwaekwu  
**Semester:** Fall 2026

## 1. Introduction

This project explores two complementary machine learning approaches for business analytics. Part I applies supervised regression, regularization and Principal Component Analysis (PCA) to predict retail sales using the BigMart Sales dataset. Part II applies unsupervised clustering to the Wholesale Customers dataset to identify purchasing profiles. Experiments and evaluation results are tracked using MLflow.

## 2. Part I — Regression, Regularization and PCA

**Author:** Francisco Javier Romero Santos

### 2.1. Data
Dataset: BigMart Sales (train.csv), 8,523 rows, 12 columns. Target: `Item_Outlet_Sales`.

Cleaning:
- Missing values: `Item_Weight` (17.17%) filled with the median; `Outlet_Size` (28.28%) filled
  with the mode of its `Outlet_Type`.
- Duplicates: none found.
- `Item_Fat_Content`: 5 inconsistent labels merged into Low Fat / Regular.
- `Item_Visibility`: 526 zeros treated as missing and filled with the item mean.
- Outliers (IQR rule): `Item_Visibility` had 144 and was capped at the upper fence;
  `Item_Outlet_Sales` has 186 (kept, since they are real sales and the target).
- Dropped identifier columns `Item_Identifier` and `Outlet_Identifier`.
- Final dataset: 8,523 rows, 10 columns, no missing values.

### 2.2. Preparation
- Split: 80% train (6,818 rows) / 20% test (1,705 rows), `random_state=42`, done once and
  reused by all models.
- Encoding: `Outlet_Size` as ordinal (Small < Medium < High); the four other categorical
  columns with one-hot encoding (`drop="first"`).
- Scaling: `StandardScaler` on numeric columns, fitted on train only, inside a
  `ColumnTransformer`.
- Final feature matrix: 26 columns.

### 2.3. Regularized models
Ridge, Lasso and ElasticNet were tuned by 5-fold cross-validation on the train set only
(alpha from 1e-3 to 1e3; ElasticNet also `l1_ratio` in 0.1, 0.5, 0.9). Selected values:
Ridge alpha = 1.0, Lasso alpha = 3.16, ElasticNet alpha = 0.0032 with l1_ratio = 0.9.
Lasso had the lowest CV RMSE (1146.99) and is used in the following experiments.
Test R2 is 0.578 to 0.579 for all three, the same as the base model (0.578): regularization
did not improve predictions. Lasso removed 13 coefficients, all `Item_Type` categories.

### 2.4. PCA
PCA was fitted on the preprocessed train set (26 features). The cumulative explained variance
reaches 90% with 10 components, 95% with 14 and 99% with 21. The number of components was
chosen by 5-fold CV on the train set (PCA + LinearRegression): CV RMSE was 1393 with 5
components, 1305 with 14, 1170 with 21 and 1149 with all 26. We use 21 components (99% of the
variance), the lowest CV RMSE among the options that reduce dimension. Fewer components lose
information: PCA ranks directions by variance, not by usefulness for predicting sales.


![PCA cumulative explained variance](part1/mlruns/235033977940275931/6339b7cd2d834b668b86e70caaffa78a/artifacts/pca_explained_variance.png)

### 2.5. Model comparison
All models were evaluated on the same test set (1,705 rows). Metrics are logged in MLflow.

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Linear Regression (base) | 1070.81 | 793.03 | 0.5781 |
| Lasso (CV, alpha = 3.16) | 1069.68 | 791.87 | 0.5790 |
| PCA (21 comp.) + Linear Regression | 1094.30 | 817.39 | 0.5594 |
| PCA (21 comp.) + regularized | 1094.73 | 817.34 | 0.5591 |

Lasso has the best results on all three metrics, but its advantage over the base model is very small (about 1 unit of RMSE). The PCA models are about 24–25 RMSE units worse (about 2%) and lose about 0.02 of R². The regularized version on top of PCA does not improve on plain PCA.

### 2.6. Coefficient analysis
![Coefficients: LinearRegression vs Lasso](docs/figures/coefficients_lr_vs_lasso.png)

- `Outlet_Type` has the largest effect on sales: Supermarket Type3 (about +3300 in Linear Regression), Type1 (about +1800) and Type2 (about +1430), relative to the baseline Grocery Store. The second most important variable is `Item_MRP` (about +980 per standard deviation).
- Lasso shrinks the `Outlet_Type` coefficients (Type3 to about 3200, Type2 to about 1180) and increases slightly `Outlet_Size` and `Outlet_Establishment_Year`, which are correlated with outlet type.
- The `Item_Type` categories, `Item_Weight` and `Item_Visibility` contribute very little. Lasso sets 13 coefficients to exactly zero, all of them `Item_Type` categories, so only 13 of the 26 features remain.

### 2.7. Conclusion

- Sales are explained mainly by the outlet (its type, and to a lesser extent its size and age) and by the item price (`Item_MRP`). The characteristics of the product itself add almost nothing.
- Regularization (Ridge, Lasso, ElasticNet) did not improve prediction over the base linear model (R² about 0.578 in all cases), suggesting that regularization provided little additional predictive benefit. Its main benefit is interpretability: Lasso reaches the same performance with half of the features.
- PCA did not help. It does not reduce error, and it makes the model harder to interpret, since the components mix original variables and are ranked by variance, not by relevance for the target.
  
- **Selected model: Lasso** (test RMSE 1069.68, MAE 791.87, R² 0.579). It has the best metrics and the simplest structure. The gap with Linear Regression is small, so the choice rests mainly on parsimony.
- Limitation: R² of about 0.58 means that a linear model leaves about 42% of the variance unexplained. Non-linear models (tree ensembles) or interactions between `Outlet_Type` and `Item_MRP` could be tested as future work.

## 3. Part II — Advanced Clustering

**Author:** Alejandra Villegas

### 3.1. Objective

The objective of this study is to identify customer segments based on annual purchasing behavior and compare three unsupervised learning algorithms: K-Means, Gaussian Mixture Models (GMM) and DBSCAN.

### 3.2. Dataset and Preprocessing

The Wholesale Customers dataset was obtained from the UCI Machine Learning Repository. It contains 440 customers and eight variables, with no missing values or duplicated rows.

Six annual spending features were selected: Fresh, Milk, Grocery, Frozen, Detergents_Paper and Delicassen. Channel and Region were excluded from model training.

StandardScaler was applied to ensure comparable feature scales. All three algorithms were trained using the same standardized feature matrix.

Dataset source: https://archive.ics.uci.edu/dataset/292/wholesale+customers

### 3.3. Parameter Selection

#### 3.3.1. K-Means

Different values of k, ranging from 2 to 10, were evaluated using inertia and Silhouette Score.

The Elbow Method showed diminishing improvements in inertia after approximately five clusters. However, the highest Silhouette Score was obtained with k = 3 (0.5483). Therefore, three clusters were selected for the final model.

![kmeans elbow](mlruns/652678100244920437/1d56913e46b94c799aab3e69c09bc28e/artifacts/kmeans_elbow.png)

![kmeans silhouette](mlruns/652678100244920437/1d56913e46b94c799aab3e69c09bc28e/artifacts/kmeans_silhouette.png)

#### 3.3.2. Gaussian Mixture Models

Models with 2 to 10 components were evaluated using BIC, AIC and Silhouette Score.

Five components were selected because they achieved the minimum BIC (3336.1344), providing a favorable balance between model fit and complexity. However, the relatively low Silhouette Score indicates limited geometric separation.

![gmm bic aic](mlruns/652678100244920437/ce0333a0c36041138dcf096eb7846ae8/artifacts/gmm_bic_aic.png)

![gmm silhouette](mlruns/652678100244920437/ce0333a0c36041138dcf096eb7846ae8/artifacts/gmm_silhouette.png)

#### 3.3.3. DBSCAN

A k-distance plot was generated to examine neighborhood distances. Eighteen combinations of eps and min_samples were evaluated.

The selected configuration was eps = 0.5 and min_samples = 5, achieving the highest Silhouette Score among the tested configurations that produced multiple clusters.

This configuration identified two clusters and classified 39.55% of observations as noise.

All parameter selection curves are available in the notebook and MLflow artifacts.

![dbscan k distance](mlruns/652678100244920437/8448d00a9d2042f0b91ffd860afcf0e1/artifacts/dbscan_k_distance.png)

### 3.4. Final Model Comparison

| Metric | K-Means | GMM | DBSCAN |
|---|---:|---:|---:|
| Number of clusters | 3 | 5 | 2 |
| Silhouette Score | 0.5483 | 0.1366 | 0.5210 |
| Inertia | 1608.4311 | — | — |
| BIC | — | 3336.1344 | — |
| AIC | — | 2768.0727 | — |
| Noise (%) | 0 | 0 | 39.55 |

The DBSCAN Silhouette Score was calculated excluding noise observations. K-Means and GMM do not explicitly identify noise points.

K-Means achieved the highest Silhouette Score but produced highly imbalanced clusters. GMM generated more differentiated purchasing profiles, although its clusters showed weaker separation. DBSCAN effectively identified unusual purchasing behavior but classified a substantial proportion of customers as noise.

### 3.5. Agreement Between Clustering Methods

The Adjusted Rand Index was calculated for each pair of algorithms using all customer observations.

| Comparison | Adjusted Rand Index |
|---|---:|
| K-Means vs GMM | 0.0756 |
| K-Means vs DBSCAN | 0.1403 |
| GMM vs DBSCAN | 0.2404 |

The low ARI values indicate that the algorithms identify different customer structures. GMM and DBSCAN show the highest agreement, although their similarity remains limited.

### 3.6. Interactive 3D Visualizations

PCA was applied exclusively for visualization purposes. The first three principal components explain 84.79% of the original variance.

The interactive Plotly visualizations illustrate the dominant cluster identified by K-Means, the overlapping groups generated by GMM and the noise observations detected by DBSCAN.

All three visualizations were saved as HTML artifacts in MLflow.

### 3.7. Customer Profiles

The original spending values were used to interpret the resulting clusters.

**K-Means:** Identified a dominant group of moderate-spending customers, a group with high grocery and dairy expenditures, and a small group of customers with extreme spending patterns.

**GMM:** Identified more differentiated purchasing profiles, including grocery and dairy buyers, fresh and frozen product buyers, and customers with extreme expenditures.

**DBSCAN:** Identified a main group of moderate-spending customers, a small group characterized by high spending on fresh products, and customers with less typical purchasing behavior classified as noise.

### 3.8. Conclusion

The three clustering methods do not identify the same customer groups, as demonstrated by the low Adjusted Rand Index values. DBSCAN classifies 39.55% of customers as noise, identifying less typical purchasing patterns. Although K-Means achieves the highest Silhouette Score, its cluster distribution is highly imbalanced. GMM is considered the most useful approach for business-oriented customer segmentation in this study because it provides more differentiated purchasing profiles, despite their limited geometric separation. Overall, the results demonstrate the trade-off between cluster separation, business interpretability and outlier detection.

### 3.9. Reproducibility and Experiment Tracking

All clustering experiments were tracked using MLflow 2.22.0 under the Part2_Clustering experiment.

The tracking records include tested parameters, evaluation metrics, fitted models, cluster assignments, GMM membership probabilities, parameter selection curves, customer profiles and interactive HTML visualizations.

## 4. General Conclusion

The regression analysis shows that Lasso provides nearly identical predictive performance to the baseline while reducing the number of nonzero coefficients. PCA does not improve sales prediction in this study. The clustering analysis shows that geometric separation and practical interpretability are distinct objectives: K-Means achieves the highest observed Silhouette Score, while GMM offers more differentiated purchasing profiles and DBSCAN identifies observations outside dense regions. Together, the two studies demonstrate the importance of selecting models according to the analytical objective, rather than relying on a single metric.

## 5. Experiment Tracking and Reproducibility

Both parts use MLflow to document model parameters, evaluation metrics and artifacts. The final validation of the shared tracking directory and notebook execution from a fresh repository clone remains pending. The initial data-dependent cleaning operations in Part I should also be checked for possible leakage before interpreting test performance as fully independent.
