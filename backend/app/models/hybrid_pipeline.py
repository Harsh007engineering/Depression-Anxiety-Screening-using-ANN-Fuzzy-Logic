"""
Hybrid Neuro-Fuzzy Integration Pipeline
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

import os
from typing import List, Dict, Any
from .ann_model import MentalHealthANN
from .fuzzy_engine import MentalHealthFuzzyEngine
from ..core.constants import DASS21_QUESTIONS, score_to_category


class MentalHealthHybridPipeline:
    """
    Two-Stage Hybrid Neuro-Fuzzy Screening Architecture:
      Stage 1: ANN Multi-Layer Perceptron (Predicts full 42-item DASS severity from 21 items)
      Stage 2: Mamdani Fuzzy Inference System (Smooth linguistic triage & rule-based XAI)
    """

    def __init__(self, ann_weights_path: str = None):
        self.ann = MentalHealthANN()
        self.fuzzy = MentalHealthFuzzyEngine()
        self.weights_path = ann_weights_path

        if ann_weights_path and os.path.exists(ann_weights_path):
            self.ann.load(ann_weights_path)

        self._dep_indices = [i for i, q in enumerate(DASS21_QUESTIONS) if q["subscale"] == "Depression"]
        self._anx_indices = [i for i, q in enumerate(DASS21_QUESTIONS) if q["subscale"] == "Anxiety"]
        self._str_indices = [i for i, q in enumerate(DASS21_QUESTIONS) if q["subscale"] == "Stress"]

    def screen(self, responses_21: List[int], contextual_stress_factor: float = 0.0) -> Dict[str, Any]:
        """Executes end-to-end Neuro-Fuzzy screening for a 21-item DASS-21 questionnaire."""
        if len(responses_21) != 21:
            raise ValueError(f"Expected 21 questionnaire items, got {len(responses_21)}")

        # 1. Classical DASS-21 Naive Formula (Raw 7-item sum * 2)
        raw_dep = sum(responses_21[i] for i in self._dep_indices) * 2
        raw_anx = sum(responses_21[i] for i in self._anx_indices) * 2
        raw_str = sum(responses_21[i] for i in self._str_indices) * 2

        # 2. Stage 1: ANN Forward Pass (trained on real OpenPsychometrics 21 -> 42 mapping)
        if self.ann.is_trained:
            ann_preds = self.ann.predict(responses_21)
            eval_dep_score = ann_preds["depression"]["score"]
            eval_anx_score = ann_preds["anxiety"]["score"]
            eval_str_score = ann_preds["stress"]["score"]
        else:
            eval_dep_score = float(raw_dep)
            eval_anx_score = float(raw_anx)
            eval_str_score = float(raw_str)
            ann_preds = {
                "depression": {"score": eval_dep_score, "class_id": score_to_category(eval_dep_score, "Depression")[1], "label": score_to_category(eval_dep_score, "Depression")[0], "probabilities": {}},
                "anxiety": {"score": eval_anx_score, "class_id": score_to_category(eval_anx_score, "Anxiety")[1], "label": score_to_category(eval_anx_score, "Anxiety")[0], "probabilities": {}},
                "stress": {"score": eval_str_score, "class_id": score_to_category(eval_str_score, "Stress")[1], "label": score_to_category(eval_str_score, "Stress")[0], "probabilities": {}},
            }

        # Explicit optional contextual adjustment (clinician post-hoc stressor sensitivity, 0.0 = pure dataset)
        effective_str_score = eval_str_score
        if contextual_stress_factor > 0:
            effective_str_score = round(min(42.0, eval_str_score + (contextual_stress_factor * 2.0)), 1)

        # 3. Stage 2: Mamdani Fuzzy Inference Engine
        fuzzy_results = self.fuzzy.infer(
            dep_score=eval_dep_score,
            anx_score=eval_anx_score,
            str_score=effective_str_score,
        )
        fuzzy_results["effective_scores"] = {
            "depression": eval_dep_score,
            "anxiety": eval_anx_score,
            "stress": effective_str_score,
            "contextual_stress_applied": float(contextual_stress_factor),
        }

        # 4. Synthesize Final Screening Report
        return {
            "dass21_raw_scores": {
                "depression": raw_dep,
                "anxiety": raw_anx,
                "stress": raw_str,
            },
            "ann_projections": ann_preds,
            "fuzzy_triage": fuzzy_results,
            "summary": {
                "risk_index": fuzzy_results["risk_index"],
                "triage_category": fuzzy_results["triage_category"],
                "triage_color": fuzzy_results["triage_color"],
                "effective_stress": effective_str_score,
                "contextual_stress_applied": float(contextual_stress_factor),
                "dominant_concern": self._determine_dominant_concern(
                    eval_dep_score, eval_anx_score, effective_str_score
                ),
            },
        }

    def _determine_dominant_concern(self, dep: float, anx: float, stress: float) -> str:
        ratios = {"Depression": dep / 42.0, "Anxiety": anx / 42.0, "Stress": stress / 42.0}
        max_sub = max(ratios, key=ratios.get)
        if ratios[max_sub] < 0.2:
            return "None (Healthy Baseline)"
        return max_sub
