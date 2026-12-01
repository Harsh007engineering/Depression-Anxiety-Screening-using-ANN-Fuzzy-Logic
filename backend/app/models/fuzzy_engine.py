"""
Mamdani Fuzzy Inference System (FIS) for Mental Health Triage & Explainability
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

import numpy as np
from typing import Dict, List, Any, Tuple


TERMS = ["Normal", "Mild", "Moderate", "Severe", "Extremely_Severe"]
RISK_NAMES = ["Minimal", "Mild", "Moderate", "Severe", "Critical"]


class FuzzySet:
    """Represents a fuzzy set with triangular or trapezoidal membership."""

    def __init__(self, name: str, mtype: str, params: List[float]):
        self.name = name
        self.mtype = mtype  # 'trimf' or 'trapmf'
        self.params = params

    def membership(self, x: float | np.ndarray) -> float | np.ndarray:
        if self.mtype == "trimf":
            a, b, c = self.params
            with np.errstate(divide="ignore", invalid="ignore"):
                term1 = (x - a) / (b - a) if b != a else np.zeros_like(x)
                term2 = (c - x) / (c - b) if c != b else np.zeros_like(x)
                val = np.maximum(0.0, np.minimum(term1, term2))
            return np.where(np.isnan(val), 0.0, val)
        elif self.mtype == "trapmf":
            a, b, c, d = self.params
            with np.errstate(divide="ignore", invalid="ignore"):
                term1 = (x - a) / (b - a) if b != a else np.ones_like(x)
                term2 = (d - x) / (d - c) if d != c else np.ones_like(x)
                val = np.maximum(0.0, np.minimum(np.minimum(term1, 1.0), term2))
            return np.where(np.isnan(val), 0.0, val)
        else:
            raise ValueError(f"Unsupported membership type: {self.mtype}")


class LinguisticVariable:
    """A linguistic variable composed of multiple fuzzy terms."""

    def __init__(self, name: str, universe: Tuple[float, float], terms: Dict[str, FuzzySet]):
        self.name = name
        self.universe = universe
        self.terms = terms

    def get_memberships(self, value: float) -> Dict[str, float]:
        clamped_val = float(np.clip(value, self.universe[0], self.universe[1]))
        return {name: float(fset.membership(clamped_val)) for name, fset in self.terms.items()}


class FuzzyRule:
    """Mamdani Fuzzy Rule with Antecedent and Consequent."""

    def __init__(self, rule_id: int, dep: str, anx: str, str_val: str, consequent: str, description: str):
        self.rule_id = rule_id
        self.dep = dep
        self.anx = anx
        self.str_val = str_val
        self.consequent = consequent
        self.description = description

    def evaluate(self, dep_mu: Dict[str, float], anx_mu: Dict[str, float], str_mu: Dict[str, float]) -> float:
        """Evaluates rule activation weight using Mamdani Min-operator (T-Norm)."""
        w_dep = dep_mu.get(self.dep, 1.0) if self.dep else 1.0
        w_anx = anx_mu.get(self.anx, 1.0) if self.anx else 1.0
        w_str = str_mu.get(self.str_val, 1.0) if self.str_val else 1.0
        return min(w_dep, w_anx, w_str)


class MentalHealthFuzzyEngine:
    """
    Complete, Consistent Mamdani Fuzzy Inference System for Mental Health Risk Triaging.
    Membership boundaries align with Lovibond & Lovibond (1995) DASS-42 clinical cutoffs,
    with soft overlaps around every clinical threshold to prevent step discontinuities.
    """

    def __init__(self):
        # 1. Linguistic Variables over DASS-42 [0, 42] universe
        self.dep_var = LinguisticVariable(
            "Depression",
            (0, 42),
            {
                "Normal": FuzzySet("Normal", "trapmf", [0, 0, 7, 10]),
                "Mild": FuzzySet("Mild", "trimf", [8, 11.5, 15]),
                "Moderate": FuzzySet("Moderate", "trimf", [13, 17, 22]),
                "Severe": FuzzySet("Severe", "trimf", [19, 24, 29]),
                "Extremely_Severe": FuzzySet("Extremely_Severe", "trapmf", [26, 30, 42, 42]),
            },
        )

        self.anx_var = LinguisticVariable(
            "Anxiety",
            (0, 42),
            {
                "Normal": FuzzySet("Normal", "trapmf", [0, 0, 5, 8]),
                "Mild": FuzzySet("Mild", "trimf", [6, 8.5, 11]),
                "Moderate": FuzzySet("Moderate", "trimf", [9, 12, 16]),
                "Severe": FuzzySet("Severe", "trimf", [14, 17, 21]),
                "Extremely_Severe": FuzzySet("Extremely_Severe", "trapmf", [18, 22, 42, 42]),
            },
        )

        self.str_var = LinguisticVariable(
            "Stress",
            (0, 42),
            {
                "Normal": FuzzySet("Normal", "trapmf", [0, 0, 11, 15]),
                "Mild": FuzzySet("Mild", "trimf", [13, 16.5, 20]),
                "Moderate": FuzzySet("Moderate", "trimf", [17, 22, 27]),
                "Severe": FuzzySet("Severe", "trimf", [24, 29.5, 35]),
                "Extremely_Severe": FuzzySet("Extremely_Severe", "trapmf", [32, 36, 42, 42]),
            },
        )

        # Output: Mental Health Risk Index (0 to 100)
        self.risk_var = LinguisticVariable(
            "Risk_Index",
            (0, 100),
            {
                "Minimal": FuzzySet("Minimal", "trapmf", [0, 0, 15, 25]),
                "Mild": FuzzySet("Mild", "trimf", [18, 30, 42]),
                "Moderate": FuzzySet("Moderate", "trimf", [35, 52, 68]),
                "Severe": FuzzySet("Severe", "trimf", [60, 75, 88]),
                "Critical": FuzzySet("Critical", "trapmf", [80, 90, 100, 100]),
            },
        )

        # 2. Complete 5 x 5 x 5 = 125 Non-Contradictory Clinical Rule Base
        self.rules = self._init_rule_base()

        # Precompute output membership evaluation grid for fast Centroid Defuzzification
        self.y_resolution = np.linspace(0, 100, 1001)
        self._risk_term_curves = {
            cname: fset.membership(self.y_resolution)
            for cname, fset in self.risk_var.terms.items()
        }

    def _init_rule_base(self) -> List[FuzzyRule]:
        """
        Generates a complete, strictly monotonic 125-rule Mamdani rule base across
        all (Depression, Anxiety, Stress) linguistic combinations with zero gaps
        and zero contradictory Minimal-vs-Critical rule overlaps.
        """
        rules: List[FuzzyRule] = []
        rid = 1

        for d_idx, d in enumerate(TERMS):
            for a_idx, a in enumerate(TERMS):
                for s_idx, s in enumerate(TERMS):
                    primary_max = max(d_idx, a_idx)
                    overall_max = max(d_idx, a_idx, s_idx)

                    # Monotonically non-decreasing clinical synthesis:
                    # Baseline equals the highest affected subscale tier (Lovibond equated percentiles)
                    rank = overall_max

                    # Escalations for severe primary pathology or multi-domain comorbidity
                    if primary_max == 4 or (d_idx >= 3 and a_idx >= 3):
                        rank = 4
                    elif (d_idx == 3 or a_idx == 3) and s_idx == 4:
                        rank = 4
                    elif d_idx == 2 and a_idx == 2 and s_idx == 4:
                        rank = 4
                    elif s_idx == 4 and primary_max <= 1:
                        # Isolated extreme stress with mild/normal Dep & Anx: Severe burnout priority
                        rank = 3
                    elif primary_max >= 2 and s_idx >= 3:
                        rank = max(rank, 3)
                    elif d_idx == 1 and a_idx == 1 and s_idx >= 2:
                        rank = max(rank, 2)

                    cons = RISK_NAMES[rank]
                    d_lbl = d.replace("_", " ")
                    a_lbl = a.replace("_", " ")
                    s_lbl = s.replace("_", " ")

                    if rank == 0:
                        desc = "All three indicators (Depression, Anxiety, Stress) lie within healthy baseline ranges."
                    elif d_idx >= a_idx and d_idx >= s_idx:
                        desc = (
                            f"Primary depressive profile ({d_lbl}) with {a_lbl} anxiety and "
                            f"{s_lbl} stress -> {cons} triage priority."
                        )
                    elif a_idx >= d_idx and a_idx >= s_idx:
                        desc = (
                            f"Primary autonomic anxiety ({a_lbl}) with {d_lbl} depression and "
                            f"{s_lbl} stress -> {cons} triage priority."
                        )
                    else:
                        desc = (
                            f"Elevated stress strain ({s_lbl}) alongside {d_lbl} depression and "
                            f"{a_lbl} anxiety -> {cons} triage priority."
                        )

                    rules.append(FuzzyRule(rid, d, a, s, cons, desc))
                    rid += 1
        return rules

    def infer(self, dep_score: float, anx_score: float, str_score: float) -> Dict[str, Any]:
        """
        Executes Mamdani Fuzzy Inference Pipeline:
          1. Fuzzification
          2. Rule Activation (Min T-Norm)
          3. Output Fuzzy Set Clipping & Aggregation (Max T-Conorm)
          4. Center of Gravity (Centroid) Defuzzification
        """
        dep_mu = self.dep_var.get_memberships(dep_score)
        anx_mu = self.anx_var.get_memberships(anx_score)
        str_mu = self.str_var.get_memberships(str_score)

        fired_rules = []
        consequent_activations = {name: 0.0 for name in RISK_NAMES}

        for rule in self.rules:
            weight = rule.evaluate(dep_mu, anx_mu, str_mu)
            if weight > 0.001:
                fired_rules.append(
                    {
                        "rule_id": rule.rule_id,
                        "description": rule.description,
                        "consequent": rule.consequent,
                        "weight": round(float(weight), 4),
                    }
                )
                if weight > consequent_activations[rule.consequent]:
                    consequent_activations[rule.consequent] = float(weight)

        fired_rules.sort(key=lambda r: r["weight"], reverse=True)

        aggregated_mu = np.zeros_like(self.y_resolution)
        for cname, alpha in consequent_activations.items():
            if alpha > 0.0:
                clipped = np.minimum(alpha, self._risk_term_curves[cname])
                aggregated_mu = np.maximum(aggregated_mu, clipped)

        area = float(np.sum(aggregated_mu))
        if area > 1e-6:
            risk_index = float(np.sum(self.y_resolution * aggregated_mu) / area)
        else:
            risk_index = float(np.clip((dep_score + anx_score + str_score) / 126.0 * 100.0, 0.0, 100.0))

        triage_category, triage_color = self._get_triage_tier(risk_index)
        action_plan = self._get_action_plan(triage_category)

        return {
            "risk_index": round(risk_index, 1),
            "triage_category": triage_category,
            "triage_color": triage_color,
            "fuzzified_inputs": {
                "Depression": {k: round(v, 3) for k, v in dep_mu.items() if v > 0.01},
                "Anxiety": {k: round(v, 3) for k, v in anx_mu.items() if v > 0.01},
                "Stress": {k: round(v, 3) for k, v in str_mu.items() if v > 0.01},
            },
            "consequent_activations": {k: round(v, 3) for k, v in consequent_activations.items()},
            "fired_rules_count": len(fired_rules),
            "top_fired_rules": fired_rules[:5],
            "action_plan": action_plan,
        }

    def _get_triage_tier(self, risk_index: float) -> Tuple[str, str]:
        if risk_index < 25.0:
            return "Minimal Risk", "#10b981"
        elif risk_index < 45.0:
            return "Mild Vulnerability", "#06b6d4"
        elif risk_index < 68.0:
            return "Moderate Concern", "#f59e0b"
        elif risk_index < 85.0:
            return "High Risk / Severe", "#f97316"
        else:
            return "Critical Priority", "#ef4444"

    def _get_action_plan(self, tier: str) -> Dict[str, Any]:
        plans = {
            "Minimal Risk": {
                "title": "Healthy State & Preventative Care",
                "recommendation": "Your indicators are within healthy adaptive limits. Maintain healthy sleep hygiene, regular physical activity, and social connections.",
                "urgency": "Low / Routine",
                "next_steps": [
                    "Maintain regular exercise",
                    "Practice daily mindfulness",
                    "Retest periodically",
                ],
            },
            "Mild Vulnerability": {
                "title": "Early Stress Management & Self-Care",
                "recommendation": "Mild affective or tension fluctuations observed. Structured stress reduction and talking to close mentors or counselors is advised.",
                "urgency": "Moderate / Self-Monitoring",
                "next_steps": [
                    "Deep breathing & relaxation routines",
                    "Limit late-night screen time",
                    "Utilize university or community wellness resources",
                ],
            },
            "Moderate Concern": {
                "title": "Clinical Consultation Recommended",
                "recommendation": "Symptoms are causing non-trivial psychological strain. We recommend consulting a licensed psychologist or counseling services.",
                "urgency": "High / Schedule Assessment",
                "next_steps": [
                    "Schedule a session with a counselor or clinician",
                    "Engage in cognitive behavioral coping strategies",
                    "Involve a trusted support person",
                ],
            },
            "High Risk / Severe": {
                "title": "Formal Psychiatric & Clinical Support Needed",
                "recommendation": "Prominent clinical symptoms detected. Prompt scheduling with a qualified mental health clinician or psychiatrist is strongly recommended.",
                "urgency": "Urgent / Prompt Clinical Attention",
                "next_steps": [
                    "Book an urgent clinical intake appointment",
                    "Refrain from solitary isolation",
                    "Communicate support needs with trusted family or advisors",
                ],
            },
            "Critical Priority": {
                "title": "Immediate Crisis Intervention",
                "recommendation": "Severe acute psychological distress detected. Please seek immediate support from professional crisis helplines or emergency health services.",
                "urgency": "Immediate / Emergency Priority",
                "next_steps": [
                    "Contact National Tele-MANAS (14416 in India), 988 (US/Canada), or local crisis line",
                    "Reach out to the nearest emergency medical center immediately",
                    "Stay accompanied by trusted family or friends",
                ],
            },
        }
        return plans.get(tier, plans["Moderate Concern"])
