import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

from xgboost import XGBClassifier


# -----------------------
# Paths
# -----------------------
DATA_PATH = "data/dataset.csv"

MODEL_DIR = "model"
ART_DIR = "artifacts"

METRICS_OUT = os.path.join(ART_DIR, "metrics.csv")
TEST_X_OUT = os.path.join(ART_DIR, "test.csv")
TEST_Y_OUT = os.path.join(ART_DIR, "test_labels.csv")

LABEL_ENCODER_OUT = os.path.join(MODEL_DIR, "label_encoder.joblib")
FEATURES_OUT = os.path.join(MODEL_DIR, "feature_columns.json")

TARGET_CANDIDATES = ["diagnosis", "target", "label", "class"]  # auto-detect


def _ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)
    os.makedirs("data", exist_ok=True)


def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    # Drop common non-feature columns
    drop_cols = []
    for c in ["id", "Unnamed: 32"]:
        if c in df.columns:
            drop_cols.append(c)
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Remove fully-empty columns
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)

    return df


def detect_target_column(df: pd.DataFrame) -> str:
    for c in TARGET_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not auto-detect target column. Expected one of {TARGET_CANDIDATES}. "
        f"Found columns: {df.columns.tolist()}"
    )


def _make_onehot_encoder():
    # sklearn changed sparse->sparse_output in newer versions
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", _make_onehot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def compute_metrics(y_true, y_pred, y_proba, n_classes: int):
    avg = "binary" if n_classes == 2 else "weighted"

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }

    if n_classes == 2:
        out["auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
    else:
        out["auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))

    return out


def main():
    _ensure_dirs()

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing {DATA_PATH}. Put your Kaggle CSV there.")

    df = pd.read_csv(DATA_PATH)
    df = sanitize_df(df)

    target_col = detect_target_column(df)

    X = df.drop(columns=[target_col])
    y_raw = df[target_col].astype(str)

    # Save feature columns for Streamlit alignment
    feature_cols = X.columns.tolist()
    with open(FEATURES_OUT, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    # Encode target labels to 0..K-1
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    joblib.dump(le, LABEL_ENCODER_OUT)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save held-out test split for Streamlit confusion matrix/report
    X_test.to_csv(TEST_X_OUT, index=False)
    pd.DataFrame({"y": y_test}).to_csv(TEST_Y_OUT, index=False)

    n_classes = len(np.unique(y))
    preprocessor = make_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=4000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    # XGBoost config
    if n_classes == 2:
        xgb = XGBClassifier(
            n_estimators=450,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
    else:
        xgb = XGBClassifier(
            n_estimators=600,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        )

    models["XGBoost"] = xgb

    save_names = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "KNN": "knn.joblib",
        "Naive Bayes": "naive_bayes.joblib",
        "Random Forest": "random_forest.joblib",
        "XGBoost": "xgboost.joblib",
    }

    rows = []
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        m = compute_metrics(y_test, y_pred, y_proba, n_classes)
        m["model"] = name
        rows.append(m)

        joblib.dump(pipe, os.path.join(MODEL_DIR, save_names[name]))

    metrics_df = (
        pd.DataFrame(rows)[["model", "accuracy", "auc", "precision", "recall", "f1", "mcc"]]
        .sort_values("auc", ascending=False)
    )
    metrics_df.to_csv(METRICS_OUT, index=False)

    print("\n✅ Training complete.")
    print(f"Target column detected: {target_col}")
    print(f"Saved metrics: {METRICS_OUT}")
    print(f"Saved models in: {MODEL_DIR}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
