import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay, classification_report


MODEL_DIR = "model"
ART_DIR = "artifacts"

METRICS_CSV = os.path.join(ART_DIR, "metrics.csv")
TEST_X = os.path.join(ART_DIR, "test.csv")
TEST_Y = os.path.join(ART_DIR, "test_labels.csv")

LABEL_ENCODER = os.path.join(MODEL_DIR, "label_encoder.joblib")
FEATURES_JSON = os.path.join(MODEL_DIR, "feature_columns.json")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "KNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}


def artifacts_exist():
    required = [METRICS_CSV, TEST_X, TEST_Y, LABEL_ENCODER, FEATURES_JSON]
    required += [os.path.join(MODEL_DIR, f) for f in MODEL_FILES.values()]
    return all(os.path.exists(p) for p in required)


def load_metrics():
    return pd.read_csv(METRICS_CSV) if os.path.exists(METRICS_CSV) else None


def load_label_encoder():
    return joblib.load(LABEL_ENCODER)


def load_features():
    with open(FEATURES_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(model_name: str):
    return joblib.load(os.path.join(MODEL_DIR, MODEL_FILES[model_name]))


def align_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    # Drop junk columns if present
    for c in ["id", "Unnamed: 32"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Drop extra columns not used in training
    extra = [c for c in df.columns if c not in feature_cols]
    if extra:
        df = df.drop(columns=extra)

    # Add missing columns as NaN (imputer in pipeline will handle)
    missing = [c for c in feature_cols if c not in df.columns]
    for c in missing:
        df[c] = np.nan

    # Ensure column order matches training
    return df[feature_cols]


st.set_page_config(page_title="ML Assignment 2 - Classifiers", layout="wide")
st.title("ML Assignment 2: Classification Models Demo")

st.caption("If artifacts are missing, run:  python model/train_and_save.py  and commit generated files.")

if not artifacts_exist():
    st.error("Training artifacts not found.")
    st.code("python model/train_and_save.py")
    st.stop()

metrics_df = load_metrics()
le = load_label_encoder()
feature_cols = load_features()

with st.sidebar:
    st.header("Controls")
    selected_model = st.selectbox("Select Model", list(MODEL_FILES.keys()))
    uploaded = st.file_uploader("Upload CSV (test data)", type=["csv"])
    has_label = st.checkbox("Uploaded CSV includes label column?")
    label_col = st.text_input("Label column name (if checked)", value="diagnosis")

pipe = load_model(selected_model)

# Required: show metrics
st.subheader("Model comparison metrics (held-out test split)")
if metrics_df is not None:
    st.dataframe(metrics_df, use_container_width=True)

# Selected model metric cards
if metrics_df is not None:
    row = metrics_df[metrics_df["model"] == selected_model]
    if len(row) == 1:
        r = row.iloc[0].to_dict()
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{r['accuracy']:.4f}")
        c1.metric("AUC", f"{r['auc']:.4f}")
        c2.metric("Precision", f"{r['precision']:.4f}")
        c2.metric("Recall", f"{r['recall']:.4f}")
        c3.metric("F1", f"{r['f1']:.4f}")
        c3.metric("MCC", f"{r['mcc']:.4f}")

# Required: confusion matrix / report
st.subheader(f"Confusion Matrix + Report (stored test split) — {selected_model}")
X_test = pd.read_csv(TEST_X)
y_test = pd.read_csv(TEST_Y)["y"].values
y_pred = pipe.predict(X_test)

fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
st.pyplot(fig, clear_figure=True)

st.text("Classification report (stored test split):")
st.code(classification_report(y_test, y_pred, zero_division=0))

# Required: CSV upload + predictions
st.subheader("Upload CSV → Predict (and optionally evaluate)")
if uploaded is None:
    st.info("Upload a CSV to run predictions.")
else:
    df_up = pd.read_csv(uploaded)

    if has_label and label_col in df_up.columns:
        y_raw = df_up[label_col].astype(str).values
        X_up = df_up.drop(columns=[label_col])
        X_up = align_features(X_up, feature_cols)

        try:
            y_true = le.transform(y_raw)
        except Exception:
            st.error("Uploaded label values do not match training labels.")
            st.stop()

        preds = pipe.predict(X_up)

        st.write("Classification report (uploaded CSV):")
        st.code(classification_report(y_true, preds, zero_division=0))

        fig2, ax2 = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_true, preds, ax=ax2)
        st.pyplot(fig2, clear_figure=True)

        out = df_up.copy()
        out["pred_encoded"] = preds
        out["pred_label"] = le.inverse_transform(preds)
        st.dataframe(out.head(50), use_container_width=True)

        st.download_button(
            "Download predictions CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )
    else:
        X_up = align_features(df_up, feature_cols)
        preds = pipe.predict(X_up)

        out = df_up.copy()
        out["pred_encoded"] = preds
        out["pred_label"] = le.inverse_transform(preds)
        st.dataframe(out.head(50), use_container_width=True)

        st.download_button(
            "Download predictions CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )
