"""
ANN Training, Evaluation, and Real Test-Set Sampling Script
Dataset: Real OpenPsychometrics DASS-42 Survey Dataset (N = 34,551 validated humans)
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

import json
import os
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from training.dataset_loader import load_real_dass_dataset
from app.core.constants import DASS21_QUESTIONS, score_to_category
from app.models.ann_model import MentalHealthANN


def _build_real_test_samples(df_test: pd.DataFrame, q_cols: list) -> dict:
    """
    Extracts strictly unseen, anonymized real human respondents from the held-out test split:
      - 4 featured real clinical profiles spanning Minimal Baseline -> Acute Distress
      - 200 stratified random unseen test cases (40 per worst clinical severity tier)
    """
    max_cls = df_test[["dep_class", "anx_class", "str_class"]].max(axis=1)
    df_test = df_test.copy()
    df_test["worst_class"] = max_cls

    def _to_record(row, profile_id=None, name=None, subtitle=None):
        rec = {
            "id": profile_id or f"op_{int(row['source_row_id'])}",
            "source_row_id": int(row["source_row_id"]),
            "name": name or f"Participant #{int(row['source_row_id'])}",
            "subtitle": subtitle or (
                f"Real unseen test case (Age {int(row['age'])}, {row['country']}) — "
                f"True DASS-42: Dep {int(row['dep_score'])}, Anx {int(row['anx_score'])}, Str {int(row['str_score'])}"
            ),
            "age": int(row["age"]),
            "country": str(row["country"]),
            "contextual_stress": 0.0,
            "responses": [int(row[c]) for c in q_cols],
            "ground_truth_dass42": {
                "depression": {"score": int(row["dep_score"]), "label": str(row["dep_label"])},
                "anxiety": {"score": int(row["anx_score"]), "label": str(row["anx_label"])},
                "stress": {"score": int(row["str_score"]), "label": str(row["str_label"])},
            },
        }
        return rec

    # Pick 4 genuine representative unseen participants deterministically by real clinical profile criteria
    baseline_cands = df_test[
        (df_test["dep_score"] <= 4) & (df_test["anx_score"] <= 4) & (df_test["str_score"] <= 6)
    ]
    moderate_anx_cands = df_test[
        (df_test["dep_class"] <= 1) & (df_test["anx_class"].isin([2, 3])) & (df_test["str_class"] == 2)
    ]
    severe_dep_cands = df_test[
        (df_test["dep_score"].between(24, 27)) & (df_test["anx_class"].isin([1, 2])) & (df_test["str_class"].isin([1, 2]))
    ]
    acute_crisis_cands = df_test[
        (df_test["dep_class"] == 4) & (df_test["anx_class"] == 4) & (df_test["str_class"] == 4)
    ]

    featured_specs = [
        (
            "real_baseline",
            "Healthy Baseline (Real Case)",
            "Actual test-set participant within normal baseline across all subscales",
            baseline_cands.iloc[0],
        ),
        (
            "real_moderate_anxiety",
            "Moderate Anxiety & Strain (Real Case)",
            "Actual test-set participant with elevated autonomic anxiety & moderate stress",
            moderate_anx_cands.iloc[0],
        ),
        (
            "real_severe_depression",
            "Severe Depression Profile (Real Case)",
            "Actual test-set participant with high depressive severity & low-moderate anxiety",
            severe_dep_cands.iloc[0],
        ),
        (
            "real_acute_crisis",
            "Acute Multi-Domain Distress (Real Case)",
            "Actual test-set participant in severe-to-extreme distress across all 3 scales",
            acute_crisis_cands.iloc[0],
        ),
    ]

    featured = []
    for pid, title, desc, row in featured_specs:
        gt_note = f"True 42-item score — Dep: {int(row['dep_score'])}, Anx: {int(row['anx_score'])}, Str: {int(row['str_score'])}"
        featured.append(_to_record(row, profile_id=pid, name=title, subtitle=f"{desc} ({gt_note})"))

    # Stratified sample pool of 200 real test cases (40 per worst_class 0..4)
    rng = np.random.default_rng(42)
    pool = []
    for tier in range(5):
        tier_df = df_test[df_test["worst_class"] == tier]
        n_pick = min(40, len(tier_df))
        chosen_idx = rng.choice(tier_df.index.values, size=n_pick, replace=False)
        for idx in chosen_idx:
            pool.append(_to_record(df_test.loc[idx]))

    return {
        "dataset_source": "OpenPsychometrics DASS-42 (2019, held-out unseen 15% test split)",
        "featured_profiles": featured,
        "random_test_pool": pool,
    }


def train_and_evaluate():
    print("=" * 72)
    print("Step 1: Loading REAL OpenPsychometrics DASS-42 Dataset...")
    df = load_real_dass_dataset()
    q_cols = [f"Q{q['id']}" for q in DASS21_QUESTIONS]
    X = df[q_cols].values

    y_scores = {
        "dep": df["dep_score"].values,
        "anx": df["anx_score"].values,
        "str": df["str_score"].values,
    }
    y_classes = {
        "dep": df["dep_class"].values,
        "anx": df["anx_class"].values,
        "str": df["str_class"].values,
    }

    print(f"Loaded {len(df):,} validated human respondents.")
    print("Step 2: Splitting deterministically into 70% Train / 15% Val / 15% Test...")
    indices = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, random_state=42, stratify=df["dep_class"].values
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=42, stratify=df["dep_class"].values[temp_idx]
    )

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    train_scores = {k: v[train_idx] for k, v in y_scores.items()}
    train_classes = {k: v[train_idx] for k, v in y_classes.items()}
    test_scores = {k: v[test_idx] for k, v in y_scores.items()}
    test_classes = {k: v[test_idx] for k, v in y_classes.items()}

    print(f"Split sizes -> Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")
    print("Step 3: Training Multi-Layer Perceptron (64 -> 32, ReLU, alpha=0.5, early_stopping=True)...")

    metadata = {
        "dataset_source": "OpenPsychometrics DASS-42 (VCL-validated)",
        "raw_total_respondents": 39775,
        "cleaned_respondents": int(len(df)),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "architecture": "21 -> 64 -> 32 (ReLU, StandardScaler, alpha=0.5)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    model = MentalHealthANN(hidden_layer_sizes=(64, 32), alpha=0.5)
    model.fit(X_train, train_scores, train_classes, metadata=metadata)

    print("\n" + "=" * 72)
    print(f"Step 4: Evaluating Unseen Held-Out Test Set ({len(test_idx):,} real participants)")
    print("=" * 72)

    X_test_scaled = model.scaler.transform(X_test)
    df_test = df.iloc[test_idx].copy()

    subscale_results = {}
    naive_cols = {"dep": "dep_naive2x", "anx": "anx_naive2x", "str": "str_naive2x"}

    for subscale, sub_name in [("dep", "Depression"), ("anx", "Anxiety"), ("str", "Stress")]:
        reg = getattr(model, f"reg_{subscale}")
        clf = getattr(model, f"clf_{subscale}")

        preds_score = np.clip(reg.predict(X_test_scaled), 0.0, 42.0)
        preds_cls_from_reg = np.array([score_to_category(s, sub_name)[1] for s in preds_score])
        preds_cls_direct = clf.predict(X_test_scaled)

        # True full 42-item targets
        true_s = test_scores[subscale]
        true_c = test_classes[subscale]

        # Standard DASS-21 (raw * 2) heuristic baseline on exact same test respondents
        naive_s = df_test[naive_cols[subscale]].values
        naive_c = np.array([score_to_category(s, sub_name)[1] for s in naive_s])

        mae_ann = float(mean_absolute_error(true_s, preds_score))
        rmse_ann = float(np.sqrt(mean_squared_error(true_s, preds_score)))
        r2_ann = float(r2_score(true_s, preds_score))
        acc_ann = float(accuracy_score(true_c, preds_cls_from_reg))
        wf1_ann = float(f1_score(true_c, preds_cls_from_reg, average="weighted"))
        mf1_ann = float(f1_score(true_c, preds_cls_from_reg, average="macro"))

        acc_clf = float(accuracy_score(true_c, preds_cls_direct))
        mae_naive = float(mean_absolute_error(true_s, naive_s))
        rmse_naive = float(np.sqrt(mean_squared_error(true_s, naive_s)))
        acc_naive = float(accuracy_score(true_c, naive_c))
        wf1_naive = float(f1_score(true_c, naive_c, average="weighted"))

        subscale_results[sub_name] = {
            "Accuracy": round(acc_ann, 4),
            "Weighted_F1": round(wf1_ann, 4),
            "Macro_F1": round(mf1_ann, 4),
            "MAE": round(mae_ann, 4),
            "RMSE": round(rmse_ann, 4),
            "R2": round(r2_ann, 4),
            "Classifier_Head_Accuracy": round(acc_clf, 4),
            "Naive_2x_Baseline": {
                "MAE": round(mae_naive, 4),
                "RMSE": round(rmse_naive, 4),
                "Accuracy": round(acc_naive, 4),
                "Weighted_F1": round(wf1_naive, 4),
            },
            "MAE_Improvement_Pct": round(((mae_naive - mae_ann) / mae_naive) * 100.0, 2),
        }

        print(f"\n--- {sub_name} (Target: Full 14-item DASS-42 Score) ---")
        print(f"Naive 2x Formula Baseline : MAE = {mae_naive:.3f} pts | RMSE = {rmse_naive:.3f} | Acc = {acc_naive*100:.2f}% | wF1 = {wf1_naive:.4f}")
        print(f"ANN MLP Regressor (21->42): MAE = {mae_ann:.3f} pts | RMSE = {rmse_ann:.3f} | R2 = {r2_ann:.4f} | Acc = {acc_ann*100:.2f}% | wF1 = {wf1_ann:.4f} | mF1 = {mf1_ann:.4f}")
        print(f"Error Reduction vs 2x     : {subscale_results[sub_name]['MAE_Improvement_Pct']:+.2f}% MAE reduction")
        print(classification_report(true_c, preds_cls_from_reg, zero_division=0))

    # Boundary calibration sanity check on extreme inputs
    zero_pred = model.predict([0] * 21)
    max_pred = model.predict([3] * 21)
    print(
        f"Boundary check -> All-0s: Dep={zero_pred['depression']['score']}, Anx={zero_pred['anxiety']['score']}, Str={zero_pred['stress']['score']} | "
        f"All-3s: Dep={max_pred['depression']['score']}, Anx={max_pred['anxiety']['score']}, Str={max_pred['stress']['score']}"
    )

    # Overall mean test accuracy across 3 subscales
    mean_acc = float(np.mean([v["Accuracy"] for v in subscale_results.values()]))
    mean_r2 = float(np.mean([v["R2"] for v in subscale_results.values()]))
    mean_mae = float(np.mean([v["MAE"] for v in subscale_results.values()]))

    summary_payload = {
        "dataset": {
            "source": "OpenPsychometrics DASS-42 Survey (2019)",
            "raw_rows": 39775,
            "cleaned_rows": int(len(df)),
            "train_rows": int(len(train_idx)),
            "val_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
        },
        "overall": {
            "mean_cutoff_accuracy": round(mean_acc, 4),
            "mean_r2": round(mean_r2, 4),
            "mean_mae": round(mean_mae, 4),
        },
        "subscales": subscale_results,
        "metadata": metadata,
    }

    save_path = os.path.join(BACKEND_DIR, "app", "models", "saved", "mental_health_ann.joblib")
    model.save(save_path)
    print(f"\nModel saved to: {save_path}")

    summary_path = os.path.join(SCRIPT_DIR, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Training summary saved to: {summary_path}")

    samples_payload = _build_real_test_samples(df_test, q_cols)
    samples_path = os.path.join(BACKEND_DIR, "app", "models", "saved", "real_test_samples.json")
    with open(samples_path, "w") as f:
        json.dump(samples_payload, f, indent=2)
    print(f"Real unseen test-set profiles saved to: {samples_path} (4 featured + {len(samples_payload['random_test_pool'])} pool)")

    return model, summary_payload


if __name__ == "__main__":
    train_and_evaluate()
