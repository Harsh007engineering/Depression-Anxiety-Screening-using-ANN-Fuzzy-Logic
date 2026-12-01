# 🧠 NeuroFuzzy Screen: Depression & Anxiety Screening using ANN & Fuzzy Logic

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-OpenPsychometrics%20DASS--42%20(N%3D34%2C551)-10b981.svg)]()
[![Explainable AI](https://img.shields.io/badge/XAI-125--Rule%20Mamdani%20FIS-ec4899.svg)]()
[![Deploy](https://img.shields.io/badge/Deploy-Vercel%20%7C%20Railway%20%7C%20Docker-2496ED.svg)]()

> **Explainable Clinical Decision Support System | Real-Data Psychometric Benchmark**  
> An interpretable mental health triage web application trained on **34,551 validity-checked respondents** from the public **OpenPsychometrics DASS-42** survey dataset, pairing **Multi-Layer Perceptron Neural Networks (ANN)** for 21-to-42 full-scale severity estimation with a **125-rule Mamdani Fuzzy Inference System (FIS)** for smooth, rule-grounded clinical triaging.

---

## 📑 Table of Contents
- [1. Motivation & Problem Formulation](#1-motivation--problem-formulation)
- [2. Real Dataset & Data Hygiene](#2-real-dataset--data-hygiene)
- [3. System Architecture](#3-system-architecture)
- [4. Soft Computing Formulations](#4-soft-computing-formulations)
- [5. Psychometric Foundation (DASS-21 & DASS-42)](#5-psychometric-foundation-dass-21--dass-42)
- [6. Unseen Test Results & Comparative Benchmark](#6-unseen-test-results--comparative-benchmark)
- [7. Web Application & UI/UX Features](#7-web-application--uiux-features)
- [8. Project Directory Structure](#8-project-directory-structure)
- [9. Installation & Running Tests](#9-installation--running-tests)
- [10. Deployment (Vercel, Railway & Docker)](#10-deployment-vercel-railway--docker)
- [11. REST API Reference](#11-rest-api-reference)

---

## 1. Motivation & Problem Formulation

Self-report screening instruments such as **DASS-21** use a concise 21-item form as a proxy for the full **42-item DASS-42** clinical assessment:
1. **Imprecision of Simple `2 × Sum` Heuristic**: Standard DASS-21 scoring simply doubles each 7-item sum (`raw × 2`). On real human survey responses, individual items carry different psychometric signal and comorbidity information across scales, leading to `2.07–2.30` point errors and boundary misclassifications on Anxiety and Stress.
2. **Crisp Boundary Cliffs**: DASS severity thresholds contain razor-thin cutoffs (e.g., Anxiety **Mild** spans only points `8–9`). A single rating ambiguity (`±1`) causes hard step jumps between clinical tiers.
3. **Black-Box AI Opacity**: Pure neural networks cannot provide human-auditable IF-THEN clinical explanations for screening recommendations.

### The Neuro-Fuzzy Solution
- **Stage 1 — Multi-Layer Perceptron (ANN)**: Takes ONLY the **21 DASS-21 screening items** and learns non-linear cross-item mappings onto the **full 42-item DASS-42 ground-truth severity** (`13.2%` average MAE error reduction vs. standard `2×` scaling, and `19.6%` MAE reduction on Anxiety).
- **Stage 2 — Mamdani Fuzzy Inference System (FIS)**: Fuzzifies all three scales into continuous Lovibond-aligned membership sets, evaluates a complete, strictly monotonic **125-rule (`5 × 5 × 5`)** Mamdani matrix, and computes a smooth **Centroid Risk Index (0–100%)** with **Explainable AI (XAI)** justifications.

---

## 2. Real Dataset & Data Hygiene

Trained and evaluated exclusively on the real **OpenPsychometrics DASS-42 Survey Dataset** ([openpsychometrics.org](https://openpsychometrics.org/_rawdata/DASS_data_21.02.19.zip), collected 2017–2019):
- **Raw Survey Records**: `39,775` human participants answering all 42 DASS items in randomized order (`1–4` scale, rescaled to standard `0–3`).
- **Documented Quality Filters Applied** (no synthetic/simulated data):
  1. Failed fake-word attention/validity checks (`VCL6 == 0 & VCL9 == 0 & VCL12 == 0` — excluded `5,192` invalid responses)
  2. Survey speeder filter (`testelapse >= 30s` — excluded `39` auto-clickers)
  3. Valid respondent age (`13 <= age <= 100` — excluded `7` invalid ages)
- **Clean Validated Dataset**: **`34,551` real respondents**, deterministically stratified split (`random_state=42`):
  - **Training Set**: `24,185` (70%)
  - **Validation Set**: `5,183` (15%)
  - **Held-Out Unseen Test Set**: `5,183` (15%) — used strictly for final metrics, empirical benchmarking, and live demo sampling.

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                   Interactive Web Application                    │
│  • 21-Item DASS-21 Guided Assessment & Progress Bar              │
│  • Real Unseen OpenPsychometrics Test Profiles + Random Sampler  │
│  • Live Ground-Truth Full DASS-42 vs. 21-Item Prediction Card    │
│  • Dual Light / Dark Theme Toggle (Responsive Mobile & Desktop)  │
│  • Animated SVG Centroid Risk Gauge & Linear Fuzzy Membership UI │
└─────────────────────────────────┬────────────────────────────────┘
                                  │ HTTP POST /api/screen
                                  ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Asynchronous Backend                  │
│  • Pydantic Schema Validation with boundary checks               │
│  • Interactive OpenAPI / Swagger Docs at `/docs`                 │
└───────────────────┬──────────────────────────────┬───────────────┘
                    │                              │
                    ▼                              ▼
     ┌─────────────────────────────┐  ┌────────────────────────────┐
     │ Stage 1: ANN Model (MLP)    │  │ Stage 2: Mamdani FIS Engine│
     │  - StandardScaler inputs    │──┤  - Trapezoidal/Triangular  │
     │  - Separate 21->64->32 MLPs │  │  - 125-Rule Monotonic Base │
     │  - Full DASS-42 estimation  │  │  - Centroid Defuzzification│
     │  - Softmax prob calibration │  │  - Triage Plan & XAI Rules │
     └─────────────────────────────┘  └────────────────────────────┘
```

---

## 4. Soft Computing Formulations

### Stage 1: Multi-Layer Perceptron (`MentalHealthANN`)
- **Input Vector**: $X = [x_1, x_2, \dots, x_{21}] \in \{0, 1, 2, 3\}^{21}$ (official DASS-21 order mapped to DASS-42 via `DASS21_TO_DASS42_ITEMS`).
- **Z-Score Standardization**: $z_i = \frac{x_i - \mu_i}{\sigma_i}$ fit solely on `X_train`.
- **Hidden Layers (per subscale)**: `21 -> 64 (ReLU) -> 32 (ReLU) -> 1`, $L_2$ penalty $\alpha = 0.5$, early stopping (`n_iter_no_change = 15`).
- **Continuous Output & Clinical Staging**: $\hat{y} \in [0, 42]$ estimates the full 14-item DASS-42 score; severity label is mapped cleanly via `score_to_category(round(y_hat))` so displayed scores and badges are 100% consistent, paired with calibrated `MLPClassifier` softmax class probabilities.

### Stage 2: Mamdani Fuzzy Inference System (`MentalHealthFuzzyEngine`)
- **Inputs**: `Depression`, `Anxiety`, `Stress` $\in [0, 42]$; **Terms**: `Normal, Mild, Moderate, Severe, Extremely_Severe`.
- **Output**: `Risk_Index` $\in [0, 100]$; **Terms**: `Minimal, Mild, Moderate, Severe, Critical`.
- **Rule Base**: Complete $5 \times 5 \times 5 = 125$ rule table guaranteeing **0 uncovered states**, **0 discrete rule monotonicity violations**, and **no contradictory Minimal-vs-Critical overlap**.
- **Inference**: Min T-Norm antecedent evaluation $\rightarrow$ Mamdani clipping $\rightarrow$ Max T-Conorm aggregation $\rightarrow$ 1,001-point numerical **Centroid Defuzzification** ($z^* = \frac{\int y \cdot \mu_{agg}(y)dy}{\int \mu_{agg}(y)dy}$).

---

## 5. Psychometric Foundation (DASS-21 & DASS-42)

Clinical cutoff bands from **Lovibond & Lovibond (1995)**:

| Severity Level | Depression (0–42) | Anxiety (0–42) | Stress (0–42) | Clinical Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **Normal** | 0 – 9 | 0 – 7 | 0 – 14 | Adaptive psychological baseline |
| **Mild** | 10 – 13 | 8 – 9 | 15 – 18 | Low-grade dysphoria / nervousness |
| **Moderate** | 14 – 20 | 10 – 14 | 19 – 25 | Noticeable distress; consultation advised |
| **Severe** | 21 – 27 | 15 – 19 | 26 – 33 | Prominent vegetative / autonomic strain |
| **Extremely Severe** | 28+ | 20+ | 34+ | Acute clinical distress; urgent priority |

---

## 6. Unseen Test Results & Comparative Benchmark

All metrics below are measured directly on the **held-out `5,183` unseen OpenPsychometrics participants** (predicting full 14-item DASS-42 ground truth strictly from the 21 DASS-21 input items):

### A. Stage 1 ANN vs. Standard `2 × DASS-21` Formula Baseline (`N = 5,183` Test Set)

| Subscale | Naive `2×` MAE | ANN MAE | MAE Error Reduction | ANN $R^2$ | Naive `2×` Acc | ANN Acc (Weighted F1) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Depression** | 1.65 pts | **1.63 pts** | -0.7% | **0.9692** | 82.10% | **82.35%** (0.8245) |
| **Anxiety** | 2.30 pts | **1.85 pts** | **-19.6%** | **0.9428** | 73.05% | **76.31%** (0.7652) |
| **Stress** | 2.27 pts | **1.92 pts** | **-15.6%** | **0.9434** | 72.89% | **75.77%** (0.7595) |

### B. Soft Computing Paradigm Comparison (`backend/training/benchmark.py`)

| Evaluation Dimension | Pure ANN | Pure FIS (`2×` Unweighted) | Hybrid Neuro-Fuzzy (Ours) | Winner |
| :--- | :--- | :--- | :--- | :--- |
| **DASS-42 Score Error (Mean MAE)** | **1.80 pts** (vs 2.07 `2×`) | 2.07 pts (`2×` sum) | **1.80 pts (-13.2% error)** | **Pure ANN & Hybrid** |
| **Severity Class Accuracy (Mean)** | 78.1% (vs 76.0% `2×`) | 76.0% | **78.1% + Continuous Risk %** | **Hybrid Neuro-Fuzzy** |
| **15% Answer Noise Stability** | 85.9% (Crisp cutoffs) | 85.7% (Crisp `2×`: 86.3%) | **87.4% (Smooth FIS)** | **Hybrid Neuro-Fuzzy** |
| **Average Single-Patient Latency** | 0.89 ms | **0.22 ms** | **1.12 ms (Real-time)** | Pure FIS / Real-time Hybrid |
| **Clinical Explainability (XAI)** | Low (Black-box weights) | High (Avg 1.6 rules) | **Optimal (Avg 2.1 rules + Centroid)** | **Hybrid Neuro-Fuzzy** |

---

## 7. Web Application & UI/UX Features

1. **Real Unseen Test-Set Cases + Live Random Sampler**:
   - Inspect 4 real stratified unseen participants from the OpenPsychometrics test set OR click **Load Random Real Patient** (`GET /api/personas/random`) to test any of 200 stratified unseen humans.
   - Displays a **Ground-Truth Full DASS-42 vs. 21-Item ANN Prediction** verification card alongside every dataset respondent.
2. **Guided 21-Item Questionnaire & Responsive Design**:
   - Mobile-first breakpoints (320px–1300px), horizontal swipe tabs on narrow screens, 2×2 Likert touch targets, and Light/Dark theme persistence.
3. **Interactive Visualizers**:
   - Animated SVG Centroid Risk Gauge, Chart.js Psychological Radar Profile, and linear numeric Fuzzy Membership Curve charts with vertical patient score markers.
4. **Explainable AI (XAI) Feed & Print Sheet**:
   - Shows exact triggered Mamdani IF-THEN clinical rules with firing weights $\alpha_k$, tailored recommendations, and print-friendly clinical intake formatting.

---

## 8. Project Directory Structure

```text
Depression-Anxiety-Screening-using-ANN-Fuzzy-Logic/
├── api/
│   └── index.py                             # Vercel ASGI serverless wrapper
├── backend/
│   ├── app/
│   │   ├── api/routes.py                    # REST handlers (/screen, /personas/random, /health)
│   │   ├── core/
│   │   │   ├── config.py                    # Centralized filesystem paths
│   │   │   ├── constants.py                 # Official DASS-21 items, DASS-42 map, & cutoffs
│   │   │   └── schemas.py                   # Pydantic input/output validation schemas
│   │   ├── models/
│   │   │   ├── ann_model.py                 # MLP Regressors & Calibrated Probability Heads
│   │   │   ├── fuzzy_engine.py              # 125-Rule Monotonic Mamdani FIS Engine
│   │   │   ├── hybrid_pipeline.py           # End-to-end ANN -> FIS Pipeline
│   │   │   └── saved/
│   │   │       ├── mental_health_ann.joblib # Trained weights & StandardScaler
│   │   │       └── real_test_samples.json   # 4 featured + 200 stratified unseen test cases
│   │   └── main.py                          # FastAPI application entrypoint
│   ├── training/
│   │   ├── data/
│   │   │   └── dass42_openpsychometrics_clean.csv.gz # Cleaned OpenPsychometrics data (N=34,551)
│   │   ├── dataset_loader.py                # OpenPsychometrics loader & quality cleaner
│   │   ├── train_ann.py                     # 70/15/15 stratified training & test evaluation
│   │   ├── benchmark.py                     # Reproducible empirical benchmark script
│   │   ├── benchmark_results.json           # Generated empirical benchmark output
│   │   └── training_summary.json            # Generated training/test metrics summary
│   ├── requirements.txt
│   ├── run_server.py                        # Local web server launcher
│   ├── test_all_features.py                 # 9-point end-to-end API & UI test suite
│   └── test_server.py                       # Automated live server integration test
├── frontend/                                # Source HTML, CSS, ES6 JS assets
├── public/                                  # Mirrored static CDN assets for Vercel
├── Dockerfile                               # Multi-stage Docker image
├── docker-compose.yml                       # Local container orchestration
├── railway.json / Procfile                  # Railway / PaaS deployment configs
├── requirements.txt                         # Lean runtime dependencies for Vercel
└── vercel.json                              # Vercel serverless & edge CDN routing config
```

---

## 9. Installation & Running Tests

```bash
git clone https://github.com/Harsh007engineering/Depression-Anxiety-Screening-using-ANN-Fuzzy-Logic.git
cd Depression-Anxiety-Screening-using-ANN-Fuzzy-Logic
pip install -r backend/requirements.txt

# Launch web server (http://localhost:8000)
python backend/run_server.py
```

### Retrain on Real Data & Run Benchmark / Tests:
```bash
python backend/training/train_ann.py
python backend/training/benchmark.py
python backend/test_server.py
# With server running on port 8000:
python backend/test_all_features.py
```

---

## 10. Deployment (Vercel, Railway & Docker)

- **Vercel**: Connected directly via `vercel.json`, `api/index.py`, lean root `requirements.txt`, and `public/` CDN static assets. Zero environment variables required.
- **Railway / Docker**:
  ```bash
  docker compose up --build
  ```

---

## 11. REST API Reference

Swagger UI is available at `/docs`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, dataset counts, & verified test metrics |
| `GET` | `/api/questions` | Standardized 21 DASS-21 items |
| `POST` | `/api/screen` | Execute Neuro-Fuzzy screening on 21 item scores |
| `GET` | `/api/personas` | 4 real unseen OpenPsychometrics test-set clinical profiles |
| `GET` | `/api/personas/random` | Sample a random unseen respondent from the 200-case test pool |
| `GET` | `/api/fuzzy-visuals` | Fuzzy membership curves across `[0, 42]` & `[0, 100]` |
| `GET` | `/api/benchmark` | Empirical comparative study metrics (`N = 5,183` test set) |

---

> ⚠️ **Clinical Disclaimer**: NeuroFuzzy Screen is an academic soft-computing decision-support prototype trained on anonymized survey data from OpenPsychometrics. It is not a medical device and does not provide formal clinical diagnoses.
