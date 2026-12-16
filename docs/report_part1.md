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


## Model comparison
All models were evaluated on the same test set (1,705 rows). Metrics are logged in MLflow.

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Linear Regression (base) | 1070.81 | 793.03 | 0.5781 |
| Lasso (CV, alpha = 3.16) | 1069.68 | 791.87 | 0.5790 |
| PCA (21 comp.) + Linear Regression | 1094.30 | 817.39 | 0.5594 |
| PCA (21 comp.) + regularized | 1094.73 | 817.34 | 0.5591 |

Lasso has the best results on all three metrics, but its advantage over the base model is very small (about 1 unit of RMSE). The PCA models are about 24 RMSE units worse (about 2%) and lose about 0.02 of R². The regularized version on top of PCA does not improve on plain PCA.

## Coefficient analysis
![Coefficients: LinearRegression vs Lasso](figures/coefficients_lr_vs_lasso.png)

- `Outlet_Type` has the largest effect on sales: Supermarket Type3 (about +3300 in Linear Regression), Type1 (about +1800) and Type2 (about +1430), relative to the baseline Grocery Store. The second most important variable is `Item_MRP` (about +980 per standard deviation).
- Lasso shrinks the `Outlet_Type` coefficients (Type3 to about 3200, Type2 to about 1180) and increases slightly `Outlet_Size` and `Outlet_Establishment_Year`, which are correlated with outlet type.
- The `Item_Type` categories, `Item_Weight` and `Item_Visibility` contribute very little. Lasso sets 13 coefficients to exactly zero, all of them `Item_Type` categories, so only 13 of the 26 features remain.

## Conclusion

- Sales are explained mainly by the outlet (its type, and to a lesser extent its size and age) and by the item price (`Item_MRP`). The characteristics of the product itself add almost nothing.
- Regularization (Ridge, Lasso, ElasticNet) did not improve prediction over the base linear model (R² about 0.578 in all cases), because the base model was not overfitting. Its main benefit is interpretability: Lasso reaches the same performance with half of the features.
- PCA did not help. It does not reduce error, and it makes the model harder to interpret, since the components mix original variables and are ranked by variance, not by relevance for the target.
  
- **Selected model: Lasso** (test RMSE 1069.68, MAE 791.87, R² 0.579). It has the best metrics and the simplest structure. The gap with Linear Regression is small, so the choice rests mainly on parsimony.
- Limitation: R² of about 0.58 means that a linear model leaves about 42% of the variance unexplained. Non-linear models (tree ensembles) or interactions between `Outlet_Type` and `Item_MRP` could be tested as future work.
