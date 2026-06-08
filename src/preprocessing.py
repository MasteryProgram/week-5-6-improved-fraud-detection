"""
preprocessing.py
----------------
Data cleaning and geolocation enrichment functions.
Each function takes a DataFrame and returns a DataFrame so they
can be tested independently and chained in notebooks.
"""

import numpy as np
import pandas as pd


# ── SHARED CLEANING ──────────────────────────────────────────────────────────

def drop_duplicates(df, label="dataset"):
    """Remove exact duplicate rows and report how many were dropped."""
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    print(f"[drop_duplicates] {label}: dropped {dropped:,} duplicate rows "
          f"({before:,} -> {len(df):,})")
    return df.reset_index(drop=True)


def report_missing(df, label="dataset"):
    """
    Print a per-column missing value summary.
    Returns a Series of missing counts (only columns with > 0 nulls).
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    pct = (missing / len(df) * 100).round(2)
    summary = pd.DataFrame({"missing": missing, "pct": pct})
    if summary.empty:
        print(f"[report_missing] {label}: no missing values found ✓")
    else:
        print(f"[report_missing] {label}:\n{summary.to_string()}")
    return missing


def drop_missing_rows(df, cols, label="dataset"):
    """
    Drop rows where ANY of the specified columns are null.
    Use when the proportion missing is small enough to discard safely.
    """
    before = len(df)
    df = df.dropna(subset=cols)
    print(f"[drop_missing_rows] {label}: dropped {before - len(df):,} rows "
          f"with nulls in {cols}")
    return df.reset_index(drop=True)


# ── GEOLOCATION ───────────────────────────────────────────────────────────────

def ip_to_int(ip_str):
    """
    Convert a dotted-decimal IPv4 string to a 32-bit integer.
    Formula: A*2^24 + B*2^16 + C*2^8 + D
    Returns np.nan for any malformed input.
    """
    try:
        parts = str(ip_str).strip().split(".")
        if len(parts) != 4:
            return np.nan
        a, b, c, d = (int(p) for p in parts)
        return float(a * 16777216 + b * 65536 + c * 256 + d)
    except (ValueError, AttributeError):
        return np.nan


def convert_ip_column(df, col="ip_address"):
    """
    Add an `ip_int` column by converting the dotted-decimal IP column to integer.
    The integer form is required for range-based lookup with merge_asof.
    """
    df = df.copy()
    df["ip_int"] = df[col].apply(ip_to_int)
    n_failed = df["ip_int"].isna().sum()
    print(f"[convert_ip_column] Converted '{col}' -> 'ip_int'. "
          f"Failed conversions: {n_failed:,}")
    return df


def merge_ip_country(fraud_df, ip_df):
    """
    Enrich fraud_df with a 'country' column via range-based IP lookup.

    Strategy:
    1. Sort ip_df by lower_bound.
    2. merge_asof (backward) finds the largest lower_bound <= each ip_int.
    3. Drop matches where ip_int > upper_bound (outside the matched range).
    4. Fill unmatched rows with 'Unknown'.

    Requires fraud_df to already have an 'ip_int' column.
    """
    if "ip_int" not in fraud_df.columns:
        raise ValueError("fraud_df must contain 'ip_int'. Call convert_ip_column() first.")

    ip_lookup = ip_df[["lower_bound_ip_address", "upper_bound_ip_address", "country"]].copy()
    ip_lookup = ip_lookup.sort_values("lower_bound_ip_address").reset_index(drop=True)

    fraud_sorted = fraud_df.sort_values("ip_int").reset_index(drop=True)

    merged = pd.merge_asof(
        fraud_sorted,
        ip_lookup,
        left_on="ip_int",
        right_on="lower_bound_ip_address",
        direction="backward"
    )

    out_of_range = merged["ip_int"] > merged["upper_bound_ip_address"]
    merged.loc[out_of_range, "country"] = np.nan
    merged["country"] = merged["country"].fillna("Unknown")
    merged = merged.drop(columns=["lower_bound_ip_address", "upper_bound_ip_address"], errors="ignore")

    n_unknown = (merged["country"] == "Unknown").sum()
    print(f"[merge_ip_country] Done. Unmatched (Unknown): {n_unknown:,} / {len(merged):,}")
    return merged


# ── DATASET-SPECIFIC CLEANING ─────────────────────────────────────────────────

def clean_fraud_data(df):
    """
    Full cleaning pipeline for Fraud_Data.csv:
    - Drop duplicates
    - Report and drop rows with null timestamps (critical for feature engineering)
    - Drop rows with age <= 0 (data errors)
    """
    df = drop_duplicates(df, label="fraud_data")
    report_missing(df, label="fraud_data")

       # Check and handle missing age
    n_missing_age = df["age"].isna().sum()
    print(f"Missing age values: {n_missing_age}")
    if n_missing_age > 0:
        df["age"] = df["age"].fillna(df["age"].median())
        print(f"Filled missing age with median: {df['age'].median()}")
    df = drop_missing_rows(df, ["signup_time", "purchase_time"], label="fraud_data")

    bad_age = df["age"] <= 0
    if bad_age.sum() > 0:
        print(f"[clean_fraud_data] Dropping {bad_age.sum()} rows with age <= 0")
        df = df[~bad_age]

    return df.reset_index(drop=True)


def clean_creditcard(df):
    """
    Minimal cleaning for creditcard.csv:
    - Drop duplicates
    - Report missing values (expected: none)
    - Ensure Class is int
    """
    df = drop_duplicates(df, label="creditcard")
    report_missing(df, label="creditcard")
    df["Class"] = df["Class"].astype(int)
    return df