# Datasets

## Problem statement
Understanding sales and customer behavior in retail/supermarkets.

## Part I: BigMart Sales
- Source: Kaggle, "BigMart Sales Data" (train.csv only)
- Root: uniabhi/bigmart-sales-data
- Size: 8,523 rows, 12 columns
- Target: `Item_Outlet_Sales` (continuous, sales of a product in a store)
- Features: Item_Weight, Item_Fat_Content, Item_Visibility, Item_Type, Item_MRP,
  Outlet_Establishment_Year, Outlet_Size, Outlet_Location_Type, Outlet_Type
  (Item_Identifier and Outlet_Identifier are identifiers)
- Question: which factors explain how much a product sells in a store, and do
  regularization and PCA improve a plain linear regression?
