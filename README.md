# ML Assignment 2 – Classification Models & Streamlit App

## a) Problem statement
Build and compare multiple classification models on a public dataset, evaluate them using standard classification metrics, and deploy an interactive Streamlit web app for model selection, evaluation, and predictions.

## b) Dataset description
- **Dataset name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** Kaggle (uciml) – Breast Cancer Wisconsin Data
- **File used:** `data/dataset.csv`
- **Rows (instances):** 569  
- **Features:** 30 numeric features (after dropping non-feature columns)
- **Target variable:** `diagnosis` (binary: `M` = malignant, `B` = benign)
- **Preprocessing:**
  - Drop non-feature columns (`id`, `Unnamed: 32` if present)
  - Imputation (median for numeric)
  - Standard scaling for numeric features
  - Label encoding for the target

## Models implemented
1. Logistic Regression  
2. Decision Tree  
3. K-Nearest Neighbors (KNN)  
4. Naive Bayes (Gaussian)  
5. Random Forest (Ensemble)  
6. XGBoost (Ensemble)

All models are trained using the same train/test split and identical preprocessing pipeline for fair comparison.

## c) Models used + Evaluation metrics comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |
| Decision Tree | 0.9298 | 0.9246 | 0.9048 | 0.9048 | 0.9048 | 0.8492 |
| kNN | 0.9561 | 0.9825 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Naive Bayes | 0.9211 | 0.9891 | 0.9231 | 0.8571 | 0.8889 | 0.8292 |
| Random Forest (Ensemble) | 0.9737 | 0.9944 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |
| XGBoost (Ensemble) | 0.9649 | 0.9921 | 1.0000 | 0.9048 | 0.9500 | 0.9258 |

## Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Very strong AUC and stable overall performance; low error rate. |
| Decision Tree | Lower performance than other models; prone to overfitting. |
| kNN | Performs well with scaling; slightly behind the best ensemble model. |
| Naive Bayes | Simple and fast, but weaker performance than other methods here. |
| Random Forest (Ensemble) | Best overall accuracy/MCC; robust and consistent. |
| XGBoost (Ensemble) | Strong model; slightly lower recall compared to Logistic/RF in this run. |

## Repository structure
├── app.py # Streamlit app entry point
├── requirements.txt # Python dependencies
├── README.md # This file
├── data/
│ └── dataset.csv # Dataset
├── model/
│ ├── train_and_save.py # Training script
│ ├── feature_columns.json
│ ├── label_encoder.joblib
│ └── *.joblib # Saved model pipelines
└── artifacts/
├── metrics.csv # Model comparison metrics
├── test.csv # Held-out test features
└── test_labels.csv # Held-out test labels