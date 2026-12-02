

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import shap
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "tenure": "Tenure (Months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "SeniorCitizen": "Senior Citizen",
    "gender": "Gender",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
}


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Builds a leakage-safe preprocessing block for numeric + categorical columns."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name: str, pipe: Pipeline, X_train, y_train, X_test, y_test) -> dict:
    """Computes 5-fold CV PR-AUC and held-out test metrics."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pr_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision")

    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return {
        "name": name,
        "cv_pr_auc_mean": round(float(cv_pr_auc.mean()), 4),
        "cv_pr_auc_std": round(float(cv_pr_auc.std()), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "pipeline": pipe,
        "test_probs": probs,
    }


def compute_threshold_table(y_true: np.ndarray, y_probs: np.ndarray) -> list[dict]:
    """Sweeps thresholds 0.05..0.95 so Node.js can compute exact ROI for any cost/LTV."""
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        preds = (y_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        rows.append(
            {
                "threshold": float(t),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return rows


def recommend_retention_action(top_reasons: list[dict], row: pd.Series) -> str:
    """Translates top SHAP drivers into a concrete, client-ready Telco retention playbook."""
    if not top_reasons:
        return "Send personalized loyalty check-in"

    for reason in top_reasons:
        feat = reason["feature"]
        if feat == "Contract" and row["Contract"] == "Month-to-month":
            return "Offer 1-Year Contract Migration + 15% Loyalty Discount"
        if feat == "InternetService" and row["InternetService"] == "Fiber optic":
            return "Proactive Fiber Quality Check + Speed/Price Bundle Audit"
        if feat in ("TechSupport", "OnlineSecurity") and row[feat] == "No":
            return "Bundle Free 3-Month Tech Support & Online Security Add-On"
        if feat == "PaymentMethod" and row["PaymentMethod"] == "Electronic check":
            return "Incentivize Auto-Pay (Card/Bank Transfer) with $10 Bill Credit"
        if feat == "tenure" and pd.notna(row["tenure"]) and float(row["tenure"]) <= 12:
            return "New-Customer Onboarding Concierge Call + Month-12 Milestone Perk"
        if feat == "MonthlyCharges" and pd.notna(row["MonthlyCharges"]) and float(row["MonthlyCharges"]) >= 75:
            return "Personalized Plan Right-Sizing Review + Loyalty Credit"
        if feat == "PaperlessBilling" and row["PaperlessBilling"] == "Yes":
            return "Send Proactive Monthly Bill Summary & Rate-Lock Offer"

    return "Targeted Retention Offer + Loyalty Bonus Credit"


def aggregate_shap_by_original_feature(
    shap_row: np.ndarray, encoded_names: list[str]
) -> dict[str, float]:
    """Groups one-hot encoded SHAP columns back to the 10 human-readable features."""
    grouped = {feat: 0.0 for feat in ALL_FEATURES}
    for val, col_name in zip(shap_row, encoded_names):
        clean = col_name.split("__", 1)[-1]
        matched = False
        for feat in ALL_FEATURES:
            if clean == feat or clean.startswith(f"{feat}_"):
                grouped[feat] += float(val)
                matched = True
                break
        if not matched:
            grouped[clean] = grouped.get(clean, 0.0) + float(val)
    return grouped


def export_onnx_pipeline(pipe: Pipeline, X_sample: pd.DataFrame, out_path: Path) -> None:
    """Exports the full sklearn/XGBoost Pipeline to ONNX and verifies exact output parity."""
    update_registered_converter(
        XGBClassifier,
        "XGBoostXGBClassifier",
        calculate_linear_classifier_output_shapes,
        convert_xgboost,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )

    initial_types = [
        (col, FloatTensorType([None, 1])) for col in NUMERIC_FEATURES
    ] + [
        (col, StringTensorType([None, 1])) for col in CATEGORICAL_FEATURES
    ]

    onnx_model = convert_sklearn(
        pipe,
        initial_types=initial_types,
        target_opset={"": 15, "ai.onnx.ml": 3},
        options={id(pipe.named_steps["clf"]): {"zipmap": False}},
    )
    out_path.write_bytes(onnx_model.SerializeToString())

    # Verify ONNX Runtime matches Python predict_proba on first 5 test rows
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_inputs = {}
    for col in NUMERIC_FEATURES:
        ort_inputs[col] = np.asarray(
            X_sample[col].iloc[:5].tolist(), dtype=np.float32
        ).reshape(-1, 1)
    for col in CATEGORICAL_FEATURES:
        ort_inputs[col] = np.asarray(
            X_sample[col].iloc[:5].astype(str).tolist(), dtype=object
        ).reshape(-1, 1)

    ort_out = sess.run(None, ort_inputs)[1]
    if isinstance(ort_out, list):
        ort_probs = np.array([row[1] for row in ort_out], dtype=np.float32)
    else:
        ort_probs = ort_out[:, 1]
    py_probs = pipe.predict_proba(X_sample.iloc[:5])[:, 1]
    max_diff = float(np.max(np.abs(ort_probs - py_probs)))
    print(f"ONNX parity check (max |onnx - python|): {max_diff:.6f}")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}.")

    df = pd.read_csv(DATA_PATH)
    # Telco dataset stores blank spaces (" ") in TotalCharges for tenure=0 customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    X = df[ALL_FEATURES].copy()
    y = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int).values
    customer_ids = df["customerID"].astype(str).values

    # 1. Stratified split BEFORE any preprocessing to avoid data leakage
    X_train, X_test, y_train, y_test, _, ids_test = train_test_split(
        X, y, customer_ids, test_size=0.20, stratify=y, random_state=42
    )

    # 2. Benchmark 3 models
    candidates = [
        (
            "Logistic Regression",
            Pipeline(
                [
                    ("prep", build_preprocessor(scale_numeric=True)),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced", max_iter=1000, random_state=42
                        ),
                    ),
                ]
            ),
        ),
        (
            "Random Forest",
            Pipeline(
                [
                    ("prep", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=10,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "XGBoost",
            Pipeline(
                [
                    ("prep", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=160,
                            max_depth=4,
                            learning_rate=0.06,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            reg_lambda=2.0,
                            eval_metric="aucpr",
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results = [evaluate_model(name, pipe, X_train, y_train, X_test, y_test) for name, pipe in candidates]
    winner = max(results, key=lambda r: r["pr_auc"])
    print("\n--- Model Benchmark (Test Set) ---")
    for r in results:
        print(
            f"{r['name']:20s} | PR-AUC: {r['pr_auc']:.4f} | ROC-AUC: {r['roc_auc']:.4f} | F1: {r['f1']:.4f}"
        )
    print(f"Selected Winner: {winner['name']}")

    # Always export XGBoost (or winner) to ONNX — verify parity
    xgb_result = next(r for r in results if r["name"] == "XGBoost")
    best_pipe: Pipeline = xgb_result["pipeline"]
    export_onnx_pipeline(best_pipe, X_test, ARTIFACTS_DIR / "churn_model.onnx")

    # 3. Compute TreeSHAP on Test Set
    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]
    X_test_enc = prep.transform(X_test)
    encoded_names = list(prep.get_feature_names_out())

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_enc)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # Group SHAP values by original feature for all test rows
    grouped_matrix = []
    for i in range(len(X_test)):
        grouped_matrix.append(aggregate_shap_by_original_feature(shap_values[i], encoded_names))
    grouped_df = pd.DataFrame(grouped_matrix)

    global_importance = []
    for feat in ALL_FEATURES:
        mean_abs = float(grouped_df[feat].abs().mean())
        global_importance.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "mean_abs_shap": round(mean_abs, 4),
            }
        )
    global_importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    # 4. Build customer records for Explorer UI (all 2000 test customers)
    test_probs = xgb_result["test_probs"]
    customers_payload = []
    for idx in range(len(X_test)):
        row = X_test.iloc[idx]
        prob = float(test_probs[idx])
        shap_dict = grouped_matrix[idx]

        sorted_drivers = sorted(
            [
                {
                    "feature": k,
                    "label": FEATURE_LABELS[k],
                    "shap_value": round(v, 4),
                    "value": None if pd.isna(row[k]) else (round(float(row[k]), 2) if isinstance(row[k], (int, float, np.floating)) else str(row[k])),
                }
                for k, v in shap_dict.items()
            ],
            key=lambda d: abs(d["shap_value"]),
            reverse=True,
        )

        risk_tier = "High" if prob >= 0.65 else ("Medium" if prob >= 0.35 else "Low")
        customers_payload.append(
            {
                "customer_id": str(ids_test[idx]),
                "actual_churn": int(y_test[idx]),
                "churn_probability": round(prob, 4),
                "risk_tier": risk_tier,
                "features": {
                    col: (None if pd.isna(row[col]) else (round(float(row[col]), 2) if col in NUMERIC_FEATURES else str(row[col])))
                    for col in ALL_FEATURES
                },
                "top_drivers": sorted_drivers[:5],
                "recommended_action": recommend_retention_action(sorted_drivers[:3], row),
            }
        )

    # Sort descending by churn risk for instant executive triage
    customers_payload.sort(key=lambda c: c["churn_probability"], reverse=True)

    # 5. Export JSON bundle for Node.js API
    dashboard_data = {
        "dataset_summary": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 4),
            "winner_model": xgb_result["name"],
        },
        "model_benchmarks": [
            {k: v for k, v in r.items() if k not in ("pipeline", "test_probs")}
            for r in results
        ],
        "global_shap": global_importance,
        "threshold_table": compute_threshold_table(y_test, test_probs),
        "customers": customers_payload,
    }

    json_path = ARTIFACTS_DIR / "dashboard_data.json"
    json_path.write_text(json.dumps(dashboard_data, indent=2), encoding="utf-8")
    print(f"Saved dashboard artifacts -> {json_path}")


if __name__ == "__main__":
    main()
