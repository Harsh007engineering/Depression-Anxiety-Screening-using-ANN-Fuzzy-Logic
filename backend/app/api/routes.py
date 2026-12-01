"""
API Route Handlers
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

import json
import os
import random
from fastapi import APIRouter, HTTPException
from ..core.schemas import ScreeningRequest, ScreeningResponse, QuestionItem
from ..core.config import (
    BENCHMARK_PATH,
    MODEL_WEIGHTS_PATH,
    REAL_TEST_SAMPLES_PATH,
    TRAINING_SUMMARY_PATH,
)
from ..core.constants import DASS21_QUESTIONS
from ..models.hybrid_pipeline import MentalHealthHybridPipeline

router = APIRouter()

# Initialize singleton pipeline (owns both ANN & Mamdani Fuzzy Engine)
pipeline = MentalHealthHybridPipeline(MODEL_WEIGHTS_PATH)


def _load_json_file(path: str, default=None):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


@router.get("/health")
def health_check():
    summary = _load_json_file(TRAINING_SUMMARY_PATH, {})
    samples = _load_json_file(REAL_TEST_SAMPLES_PATH, {})
    return {
        "status": "healthy",
        "service": "NeuroFuzzy Mental Health Screening Engine",
        "ann_model_loaded": pipeline.ann.is_trained,
        "dataset": summary.get("dataset", {}),
        "metrics": summary.get("overall", {}),
        "test_pool_count": len(samples.get("random_test_pool", [])),
    }


@router.get("/questions", response_model=list[QuestionItem])
def get_questions():
    """Returns the standardized 21 DASS items."""
    return DASS21_QUESTIONS


@router.post("/screen", response_model=ScreeningResponse)
def screen_mental_health(payload: ScreeningRequest):
    """
    Executes end-to-end Neuro-Fuzzy screening:
    ANN latent full DASS-42 estimation -> Mamdani FIS risk triaging & explainability.
    """
    try:
        result = pipeline.screen(
            responses_21=payload.responses,
            contextual_stress_factor=payload.contextual_stress,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fuzzy-visuals")
def get_fuzzy_visuals():
    """
    Computes coordinates for fuzzy membership functions across universes
    so the frontend can render dynamic interactive membership charts.
    """
    import numpy as np

    x_dass = np.linspace(0, 42, 85).tolist()

    def get_curve_points(var, x_points):
        curves = {tname: [] for tname in var.terms.keys()}
        for x in x_points:
            m = var.get_memberships(x)
            for tname, val in m.items():
                curves[tname].append(round(val, 3))
        return curves

    fz = pipeline.fuzzy
    dep_curves = get_curve_points(fz.dep_var, x_dass)
    anx_curves = get_curve_points(fz.anx_var, x_dass)
    str_curves = get_curve_points(fz.str_var, x_dass)

    x_risk = np.linspace(0, 100, 101).tolist()
    risk_curves = get_curve_points(fz.risk_var, x_risk)

    return {
        "dass_x": [round(x, 1) for x in x_dass],
        "depression": dep_curves,
        "anxiety": anx_curves,
        "stress": str_curves,
        "risk_x": [round(x, 1) for x in x_risk],
        "risk": risk_curves,
    }


@router.get("/benchmark")
def get_benchmark():
    """Returns empirical comparative benchmark results computed on held-out real test respondents."""
    data = _load_json_file(BENCHMARK_PATH)
    if data is not None:
        return data
    return {
        "metadata": {},
        "metrics": [],
        "note": "Benchmark file not generated yet. Run backend/training/benchmark.py.",
    }


@router.get("/personas")
def get_preset_personas():
    """Returns 4 real anonymized OpenPsychometrics unseen test-set profiles across severity tiers."""
    samples = _load_json_file(REAL_TEST_SAMPLES_PATH)
    if samples and "featured_profiles" in samples:
        return samples["featured_profiles"]
    raise HTTPException(
        status_code=503,
        detail="Real test sample profiles not found. Run backend/training/train_ann.py.",
    )


@router.get("/personas/random")
def get_random_real_case():
    """Samples one random anonymized real participant from the unseen 15% OpenPsychometrics test pool."""
    samples = _load_json_file(REAL_TEST_SAMPLES_PATH)
    pool = samples.get("random_test_pool", []) if samples else []
    if not pool:
        raise HTTPException(
            status_code=503,
            detail="Real test sample pool not available. Run backend/training/train_ann.py.",
        )
    return random.choice(pool)
