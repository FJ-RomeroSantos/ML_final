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
