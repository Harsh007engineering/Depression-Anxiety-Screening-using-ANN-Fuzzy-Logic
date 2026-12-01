"""
Artificial Neural Network (ANN) Module for DASS-21 to DASS-42 Severity Estimation
Trained on Real OpenPsychometrics DASS-42 Survey Dataset (N = 34,551 validated human responses)
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

import os
import joblib
import numpy as np
from typing import Dict, Any
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..core.constants import SEVERITY_LEVELS, score_to_category


class MentalHealthANN:
    """
    Multi-Layer Perceptron (MLP) Neural Network for Mental Health Screening.
    Takes 21 DASS-21 item responses (0-3) and predicts:
      1. Calibrated continuous full DASS-42 severity scores for Depression, Anxiety, and Stress [0, 42]
      2. Consistent clinical staging labels mapped from predicted scores via Lovibond & Lovibond (1995) cutoffs
      3. Multi-class probability distributions for severity confidence estimation
    """

    def __init__(self, hidden_layer_sizes=(64, 32), alpha: float = 0.5):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha

        # 1. Regressors to predict full 42-item DASS clinical subscale scores from 21 items
        self.reg_dep = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=500,
            alpha=alpha,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        self.reg_anx = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=500,
            alpha=alpha,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        self.reg_str = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=500,
            alpha=alpha,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )

        # 2. Calibrated classifiers for class probability distributions (Normal .. Extremely Severe)
        self.clf_dep = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=500,
            alpha=alpha,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        self.clf_anx = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=500,
            alpha=alpha,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        self.clf_str = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=500,
            alpha=alpha,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )

        self.scaler = StandardScaler()
        self.is_trained = False
        self.metadata: Dict[str, Any] = {}

    def fit(self, X: np.ndarray, y_scores: Dict[str, np.ndarray], y_classes: Dict[str, np.ndarray], metadata: Dict[str, Any] = None):
        """Trains the MLP regressors and classifiers on real standardized 21-item psychometric responses."""
        X_scaled = self.scaler.fit_transform(X)

        self.reg_dep.fit(X_scaled, y_scores["dep"])
        self.reg_anx.fit(X_scaled, y_scores["anx"])
        self.reg_str.fit(X_scaled, y_scores["str"])

        self.clf_dep.fit(X_scaled, y_classes["dep"])
        self.clf_anx.fit(X_scaled, y_classes["anx"])
        self.clf_str.fit(X_scaled, y_classes["str"])

        self.is_trained = True
        self.metadata = metadata or {}

    def predict(self, responses_21: list | np.ndarray) -> Dict[str, Any]:
        """
        Runs ANN forward pass on a single respondent's 21-item DASS-21 questionnaire.
        Returns continuous score projections [0, 42], consistent clinical stage labels,
        and softmax probability distributions.
        """
        if not self.is_trained:
            raise ValueError("Model is not trained. Call fit() or load() before predict().")

        x = np.array(responses_21, dtype=float).reshape(1, -1)
        x_scaled = self.scaler.transform(x)

        pred_dep_score = float(np.clip(self.reg_dep.predict(x_scaled)[0], 0.0, 42.0))
        pred_anx_score = float(np.clip(self.reg_anx.predict(x_scaled)[0], 0.0, 42.0))
        pred_str_score = float(np.clip(self.reg_str.predict(x_scaled)[0], 0.0, 42.0))

        # Map predicted continuous scores directly via DASS clinical cutoffs so score & label never contradict
        dep_label, dep_class = score_to_category(pred_dep_score, "Depression")
        anx_label, anx_class = score_to_category(pred_anx_score, "Anxiety")
        str_label, str_class = score_to_category(pred_str_score, "Stress")

        dep_probs = [float(p) for p in self.clf_dep.predict_proba(x_scaled)[0]]
        anx_probs = [float(p) for p in self.clf_anx.predict_proba(x_scaled)[0]]
        str_probs = [float(p) for p in self.clf_str.predict_proba(x_scaled)[0]]

        return {
            "depression": {
                "score": round(pred_dep_score, 1),
                "class_id": dep_class,
                "label": dep_label,
                "probabilities": {SEVERITY_LEVELS[i]: round(dep_probs[i], 3) for i in range(len(dep_probs))},
            },
            "anxiety": {
                "score": round(pred_anx_score, 1),
                "class_id": anx_class,
                "label": anx_label,
                "probabilities": {SEVERITY_LEVELS[i]: round(anx_probs[i], 3) for i in range(len(anx_probs))},
            },
            "stress": {
                "score": round(pred_str_score, 1),
                "class_id": str_class,
                "label": str_label,
                "probabilities": {SEVERITY_LEVELS[i]: round(str_probs[i], 3) for i in range(len(str_probs))},
            },
        }

    def save(self, filepath: str):
        """Saves trained model weights, scaler, and dataset provenance metadata."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "reg_dep": self.reg_dep,
                "reg_anx": self.reg_anx,
                "reg_str": self.reg_str,
                "clf_dep": self.clf_dep,
                "clf_anx": self.clf_anx,
                "clf_str": self.clf_str,
                "is_trained": self.is_trained,
                "metadata": self.metadata,
            },
            filepath,
        )

    def load(self, filepath: str):
        """Loads model weights, scaler, and metadata from disk."""
        data = joblib.load(filepath)
        self.scaler = data["scaler"]
        self.reg_dep = data["reg_dep"]
        self.reg_anx = data["reg_anx"]
        self.reg_str = data["reg_str"]
        self.clf_dep = data["clf_dep"]
        self.clf_anx = data["clf_anx"]
        self.clf_str = data["clf_str"]
        self.is_trained = data["is_trained"]
        self.metadata = data.get("metadata", {})
