## Data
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

## Preparation
- Split: 80% train (6,818 rows) / 20% test (1,705 rows), `random_state=42`, done once and
  reused by all models.
- Encoding: `Outlet_Size` as ordinal (Small < Medium < High); the four other categorical
  columns with one-hot encoding (`drop="first"`).
- Scaling: `StandardScaler` on numeric columns, fitted on train only, inside a
  `ColumnTransformer`.
- Final feature matrix: 26 columns.

## Regularized models
Ridge, Lasso and ElasticNet were tuned by 5-fold cross-validation on the train set only
(alpha from 1e-3 to 1e3; ElasticNet also `l1_ratio` in 0.1, 0.5, 0.9). Selected values:
Ridge alpha = 1.0, Lasso alpha = 3.16, ElasticNet alpha = 0.0032 with l1_ratio = 0.9.
Lasso had the lowest CV RMSE (1146.99) and is used in the following experiments.
Test R2 is 0.578 to 0.579 for all three, the same as the base model (0.578): regularization
did not improve predictions. Lasso removed 13 coefficients, all `Item_Type` categories.

## PCA
PCA was fitted on the preprocessed train set (26 features). The cumulative explained variance
reaches 90% with 10 components, 95% with 14 and 99% with 21. The number of components was
chosen by 5-fold CV on the train set (PCA + LinearRegression): CV RMSE was 1393 with 5
components, 1305 with 14, 1170 with 21 and 1149 with all 26. We use 21 components (99% of the
variance), the lowest CV RMSE among the options that reduce dimension. Fewer components lose
information: PCA ranks directions by variance, not by usefulness for predicting sales.
