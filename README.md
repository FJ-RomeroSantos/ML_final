# Advanced Machine Learning — Final Project

**ECE Paris | B3 Artificial Intelligence | Fall 2026**

## Authors

- Francisco Javier Romero Santos
- Alejandra Villegas

**Professor:** Prince Nwaekwu  
**Submission date:** December 17, 2026

## 1. Project Overview

This project explores supervised and unsupervised machine learning techniques applied to two business analytics problems: retail sales prediction and customer segmentation.

All experiments, model parameters, evaluation metrics and relevant visualization artifacts were tracked using MLflow.

## 2. Part I — Regression, Regularization and PCA

**Author:** Francisco Javier Romero Santos

**Dataset:** BigMart Sales

**Objective:** Evaluate the impact of regularization and dimensionality reduction on retail sales prediction.

### Methods

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- Principal Component Analysis (PCA)
- Five-fold cross-validation

### Main Results

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Linear Regression | 1070.81 | 793.03 | 0.5781 |
| Lasso | 1069.68 | 791.87 | 0.5790 |
| PCA + Linear Regression | 1094.30 | 817.39 | 0.5594 |
| PCA + Regularized Model | 1094.73 | 817.34 | 0.5591 |

**Selected model:** Lasso Regression.

Lasso achieved the best evaluation metrics while reducing 13 of the 26 coefficients to zero. PCA reduced dimensionality but did not improve predictive performance.

## 3. Part II — Advanced Clustering

**Author:** Alejandra Villegas

**Dataset:** Wholesale Customers — UCI Machine Learning Repository

**Objective:** Identify meaningful customer segments based on annual purchasing behavior.

### Methods

- K-Means
- Gaussian Mixture Models (GMM)
- DBSCAN
- Silhouette Score
- Adjusted Rand Index (ARI)
- Interactive 3D visualization using PCA and Plotly

### Main Results

| Metric | K-Means | GMM | DBSCAN |
|---|---:|---:|---:|
| Number of clusters | 3 | 5 | 2 |
| Silhouette Score | 0.5483 | 0.1366 | 0.5210 |
| Noise (%) | 0 | 0 | 39.55 |

The DBSCAN Silhouette Score was calculated excluding noise observations.

Three principal components were used for visualization, preserving 84.79% of the original variance.

**Selected model for business-oriented segmentation:** GMM.

Although K-Means achieved the highest Silhouette Score, GMM identified more differentiated purchasing profiles that could support targeted business strategies.

## 4. Repository Structure

```text
ML_final/
├── data/
│   ├── part1/
│   └── part2/
├── docs/
│   ├── datasets.md
│   ├── report_part1.md
│   └── report_part2.md
├── mlruns/
│   ├── 235033977940275931/
│   └── 652678100244920437/
├── part1/
│   └── part1_regression_pca.ipynb
├── part2/
│   └── Part2_Clustering.ipynb
├── .gitignore
├── README.md
├── requirements.txt
├── report.md
├── report.pdf
└── presentation.pptx
```

The root `mlruns/` directory contains the combined experiment tracking records for both parts of the project.

Additional original regression tracking files are retained as a backup inside `part1/`.

## 5. Installation

Python 3.11 is recommended for viewing the combined MLflow experiments.

Clone the repository:

```bash
git clone https://github.com/FJ-RomeroSantos/ML_final.git
cd ML_final
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 6. MLflow Experiment Tracking

The original experiments were generated using:

- Part I: MLflow 3.18.1
- Part II: MLflow 2.22.0

The combined experiment tracking directory has been successfully opened locally using MLflow 3.18.1.

### Step 1 — Enable File-Based Tracking

For Windows PowerShell:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
```

For Linux or macOS:

```bash
export MLFLOW_ALLOW_FILE_STORE=true
```

### Step 2 — Launch MLflow

From the repository root, execute:

```bash
mlflow ui --backend-store-uri ./mlruns
```

### Step 3 — Open the Interface

Open the following address in a web browser:

http://127.0.0.1:5000

Select **Model training** to access the experiments.

### Available Experiments

| Experiment | Author |
|---|---|
| part1_regression_pca | Francisco Javier Romero Santos |
| Part2_Clustering | Alejandra Villegas |

The experiments contain:

- Model configurations and hyperparameters
- Evaluation metrics
- Trained models
- Parameter selection curves
- Coefficient comparison charts
- PCA explained variance plots
- Customer segmentation results
- Interactive 3D Plotly HTML visualizations

Both experiments are accessible through the shared root `mlruns/` directory.

## 7. Notebook Execution

Both notebooks were developed using Google Colab.

The notebooks contain the methodology, Python implementation, experimental results, visualizations and interpretations.

Environment-specific dataset paths and tracking configurations may require adjustment when executing the notebooks outside Google Colab.

## 8. Final Deliverables

- [Part I — Regression Notebook](part1/part1_regression_pca.ipynb)
- [Part II — Clustering Notebook](part2/Part2_Clustering.ipynb)
- [MLflow Experiment Records](mlruns/)
- [Final Report — PDF](report.pdf)
- [Final Report — Markdown](report.md)
- [Final Presentation — PowerPoint](presentation.pptx)
- [Project Dependencies](requirements.txt)

## 9. General Conclusion

This project demonstrates that machine learning model selection should consider not only numerical performance but also model complexity, interpretability and practical objectives.

For retail sales prediction, Lasso provided a simpler model while maintaining predictive performance.

For customer segmentation, GMM provided more differentiated purchasing profiles despite weaker geometric separation.

MLflow supported systematic experiment tracking and comparison throughout both studies.

---

**ECE Paris — Advanced Machine Learning**  
**December 2026**
