"""
Real Psychometric Dataset Loader: OpenPsychometrics DASS-42 Survey Dataset
Source: https://openpsychometrics.org/_rawdata/DASS_data_21.02.19.zip (N = 39,775 raw)
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

import io
import os
import sys
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from typing import Dict, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.core.constants import (
    DASS21_QUESTIONS,
    DASS21_TO_DASS42_ITEMS,
    DASS42_SUBSCALE_ITEMS,
    CUTOFFS,
    score_to_category,
)

RAW_DATASET_URL = "https://openpsychometrics.org/_rawdata/DASS_data_21.02.19.zip"
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
CLEAN_DATASET_PATH = os.path.join(DATA_DIR, "dass42_openpsychometrics_clean.csv.gz")


def clean_raw_openpsychometrics_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Applies documented OpenPsychometrics research validity & sanity filters:
      1. Complete Likert ratings in [1, 4] across all 42 DASS items
      2. Validity check: VCL6 == 0, VCL9 == 0, VCL12 == 0 (failed fake non-word traps)
      3. Minimum completion time: testelapse >= 30 seconds (removes speeders/bots)
      4. Valid respondent age in [13, 100]
    Rescales 1..4 survey values to canonical 0..3 DASS scoring.
    """
    stats = {"raw_rows": int(len(raw_df))}
    q42_cols = [f"Q{i}A" for i in range(1, 43)]

    valid_likert = raw_df[q42_cols].isin([1, 2, 3, 4]).all(axis=1)
    valid_vcl = (raw_df["VCL6"] == 0) & (raw_df["VCL9"] == 0) & (raw_df["VCL12"] == 0)
    valid_time = raw_df["testelapse"] >= 30
    valid_age = raw_df["age"].between(13, 100)

    stats["failed_likert"] = int((~valid_likert).sum())
    stats["failed_vcl_trap"] = int((~valid_vcl).sum())
    stats["failed_speed_check"] = int((~valid_time).sum())
    stats["failed_age_bounds"] = int((~valid_age).sum())

    mask = valid_likert & valid_vcl & valid_time & valid_age
    clean_df = raw_df.loc[mask].copy().reset_index(drop=False)
    clean_df.rename(columns={"index": "source_row_id"}, inplace=True)

    # Rescale 1..4 -> 0..3 matching clinical DASS scoring manual
    for col in q42_cols:
        clean_df[col] = clean_df[col].astype(np.int8) - 1

    keep_cols = ["source_row_id"] + q42_cols + ["age", "gender", "country"]
    clean_df = clean_df[keep_cols]
    stats["clean_rows"] = int(len(clean_df))
    return clean_df, stats


def build_clean_dataset_from_raw_csv(raw_csv_path: str, output_gz_path: str = CLEAN_DATASET_PATH) -> Dict[str, int]:
    """Reads an extracted OpenPsychometrics TSV data.csv file and writes cleaned gzip CSV."""
    os.makedirs(os.path.dirname(output_gz_path), exist_ok=True)
    raw_df = pd.read_csv(raw_csv_path, sep="\t")
    clean_df, stats = clean_raw_openpsychometrics_dataframe(raw_df)
    clean_df.to_csv(output_gz_path, index=False, compression="gzip")
    return stats


def download_and_prepare_dataset(output_gz_path: str = CLEAN_DATASET_PATH) -> Dict[str, int]:
    """Downloads OpenPsychometrics DASS-42 archive and prepares cleaned dataset."""
    os.makedirs(os.path.dirname(output_gz_path), exist_ok=True)
    req = urllib.request.Request(RAW_DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = next((n for n in zf.namelist() if n.endswith("data.csv")), None)
        if not csv_name:
            raise FileNotFoundError("data.csv not found inside downloaded OpenPsychometrics archive.")
        with zf.open(csv_name) as f:
            raw_df = pd.read_csv(f, sep="\t")

    clean_df, stats = clean_raw_openpsychometrics_dataframe(raw_df)
    clean_df.to_csv(output_gz_path, index=False, compression="gzip")
    return stats


def load_real_dass_dataset(dataset_path: str = CLEAN_DATASET_PATH) -> pd.DataFrame:
    """
    Loads the real cleaned OpenPsychometrics DASS-42 dataset and extracts:
      - X features: Q1..Q21 (canonical DASS-21 item order via Lovibond 1995 correspondence)
      - Full DASS-42 targets: dep_score, anx_score, str_score (0-42 across all 14 items/subscale)
      - Clinical class targets: dep_class, anx_class, str_class (0-4) and labels
      - DASS-21 naive baseline scores: dep21_naive, anx21_naive, str21_naive (7-item sum * 2)
    """
    if not os.path.exists(dataset_path):
        print(f"Dataset not found locally at {dataset_path}. Downloading from OpenPsychometrics...")
        download_and_prepare_dataset(dataset_path)

    df_raw = pd.read_csv(dataset_path, compression="gzip")
    df = pd.DataFrame()
    df["source_row_id"] = df_raw["source_row_id"].astype(int)
    df["age"] = df_raw["age"].astype(int)
    df["gender"] = df_raw["gender"]
    df["country"] = df_raw["country"].fillna("UNK")

    # Map canonical DASS-21 items Q1..Q21 from the corresponding DASS-42 columns
    for d21_idx, d42_num in enumerate(DASS21_TO_DASS42_ITEMS, start=1):
        df[f"Q{d21_idx}"] = df_raw[f"Q{d42_num}A"].astype(int)

    # Full 42-item DASS ground-truth subscale totals (14 items each, range 0..42)
    dep42_cols = [f"Q{i}A" for i in DASS42_SUBSCALE_ITEMS["Depression"]]
    anx42_cols = [f"Q{i}A" for i in DASS42_SUBSCALE_ITEMS["Anxiety"]]
    str42_cols = [f"Q{i}A" for i in DASS42_SUBSCALE_ITEMS["Stress"]]

    df["dep_score"] = df_raw[dep42_cols].sum(axis=1).astype(int)
    df["anx_score"] = df_raw[anx42_cols].sum(axis=1).astype(int)
    df["str_score"] = df_raw[str42_cols].sum(axis=1).astype(int)

    # Standard DASS-21 naive 2x baseline using ONLY the 21 input items
    dep21_cols = [f"Q{q['id']}" for q in DASS21_QUESTIONS if q["subscale"] == "Depression"]
    anx21_cols = [f"Q{q['id']}" for q in DASS21_QUESTIONS if q["subscale"] == "Anxiety"]
    str21_cols = [f"Q{q['id']}" for q in DASS21_QUESTIONS if q["subscale"] == "Stress"]

    df["dep_raw21"] = df[dep21_cols].sum(axis=1).astype(int)
    df["anx_raw21"] = df[anx21_cols].sum(axis=1).astype(int)
    df["str_raw21"] = df[str21_cols].sum(axis=1).astype(int)

    df["dep_naive2x"] = df["dep_raw21"] * 2
    df["anx_naive2x"] = df["anx_raw21"] * 2
    df["str_naive2x"] = df["str_raw21"] * 2

    # Ground-truth DASS-42 severity classes and labels
    for key, sub_name in [("dep", "Depression"), ("anx", "Anxiety"), ("str", "Stress")]:
        classes = []
        labels = []
        for s in df[f"{key}_score"].values:
            lbl, cid = score_to_category(s, sub_name)
            labels.append(lbl)
            classes.append(cid)
        df[f"{key}_class"] = classes
        df[f"{key}_label"] = labels

    return df


if __name__ == "__main__":
    df = load_real_dass_dataset()
    print(f"Loaded REAL OpenPsychometrics dataset: {len(df):,} respondents")
    print("Depression ground-truth distribution:\n", df["dep_label"].value_counts())
    print("Anxiety ground-truth distribution:\n", df["anx_label"].value_counts())
    print("Stress ground-truth distribution:\n", df["str_label"].value_counts())
