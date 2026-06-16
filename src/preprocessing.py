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


def clean_fraud_data(df):
    """Clean Fraud_Data.csv and enforce consistent data types."""
    df = df.copy()
    df = drop_duplicates(df, label="fraud_data")

    df["signup_time"] = pd.to_datetime(df["signup_time"], errors="coerce")
    df["purchase_time"] = pd.to_datetime(df["purchase_time"], errors="coerce")
    df["class"] = pd.to_numeric(df["class"], errors="coerce").astype("Int64")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    report_missing(df, label="fraud_data")

    if df["age"].isna().any():
        median_age = int(df["age"].median(skipna=True))
        df["age"] = df["age"].fillna(median_age)
        print(f"[clean_fraud_data] Filled missing age with median: {median_age}")

    df = drop_missing_rows(
        df,
        ["signup_time", "purchase_time", "class"],
        label="fraud_data"
    )

    bad_age = df["age"] <= 0
    if bad_age.sum() > 0:
        print(f"[clean_fraud_data] Dropping {bad_age.sum()} rows with age <= 0")
        df = df.loc[~bad_age]

    df["class"] = df["class"].astype(int)
    return df.reset_index(drop=True)


def add_time_features(df):
    """Add engineered time features for Fraud_Data.csv."""
    df = df.copy()
    if "purchase_time" not in df.columns or "signup_time" not in df.columns:
        raise ValueError("DataFrame must contain 'purchase_time' and 'signup_time'.")

    df["hour_of_day"] = df["purchase_time"].dt.hour
    df["day_of_week"] = df["purchase_time"].dt.day_name()
    df["time_since_signup"] = (
        df["purchase_time"] - df["signup_time"]
    ).dt.total_seconds() / 3600.0
    return df


def add_transaction_velocity(df):
    """Add transaction frequency features using user and device history."""
    df = df.copy()
    # Sort by device + time so the time-based rolling windows are monotonic
    # within each device group (a requirement for time-window rolling).
    df = df.sort_values(["device_id", "purchase_time"]).reset_index(drop=True)
    df["user_txn_count"] = df.groupby("user_id")["user_id"].transform("count")
    df["device_txn_count"] = df.groupby("device_id")["device_id"].transform("count")

    for window in ["7D", "30D"]:
        col_name = f"device_txn_count_{window.lower()}"
        # Roll over the whole group frame (not a single Series) so `on=` can
        # reference the purchase_time column; count any always-present column.
        # groupby(sort=True) emits groups in sorted device_id order and rows in
        # their existing (purchase_time) order, which matches df's row order
        # after the sort above — so assign positionally to avoid index issues.
        rolled = df.groupby("device_id").rolling(window, on="purchase_time")["user_id"].count()
        df[col_name] = rolled.fillna(1).astype(int).to_numpy()

    return df


def build_fraud_features(df):
    """Run the full Fraud_Data feature engineering pipeline."""
    df = add_time_features(df)
    df = add_transaction_velocity(df)
    return df


# ── DATASET-SPECIFIC CLEANING ─────────────────────────────────────────────────


def clean_creditcard(df):
    """Minimal cleaning for creditcard.csv: duplicates, missing values, and type consistency."""
    df = drop_duplicates(df, label="creditcard")
    report_missing(df, label="creditcard")
    df["Class"] = df["Class"].astype(int)
    return df