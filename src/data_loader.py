"""
data_loader.py
--------------
Handles loading of all raw datasets with type correction and basic validation.
Notebooks call these functions rather than reading CSVs directly so that
path management and dtype fixes live in one place.
"""

import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_fraud_data(path=None):
    """
    Load Fraud_Data.csv and apply correct dtypes.
    Raises FileNotFoundError if the file isn't in data/raw/.
    """
    filepath = Path(path) if path else RAW_DIR / "Fraud_Data.csv"
    if not filepath.exists():
        raise FileNotFoundError(
            f"Fraud_Data.csv not found at {filepath}. "
            "Place the file in data/raw/ or pass an explicit path."
        )

    df = pd.read_csv(filepath)
    df["signup_time"] = pd.to_datetime(df["signup_time"], errors="coerce")
    df["purchase_time"] = pd.to_datetime(df["purchase_time"], errors="coerce")
    df["class"] = df["class"].astype(int)

    print(f"[load_fraud_data] Loaded {len(df):,} rows x {df.shape[1]} cols")
    return df


def load_ip_country(path=None):
    """
    Load IpAddress_to_Country.csv.
    Ensures lower/upper bounds are numeric — some exports use float notation.
    """
    filepath = Path(path) if path else RAW_DIR / "IpAddress_to_Country.csv"
    if not filepath.exists():
        raise FileNotFoundError(f"IpAddress_to_Country.csv not found at {filepath}.")

    df = pd.read_csv(filepath)
    df["lower_bound_ip_address"] = pd.to_numeric(df["lower_bound_ip_address"], errors="coerce")
    df["upper_bound_ip_address"] = pd.to_numeric(df["upper_bound_ip_address"], errors="coerce")

    print(f"[load_ip_country] Loaded {len(df):,} IP ranges")
    return df


def load_creditcard(path=None):
    """
    Load creditcard.csv (PCA-anonymised bank transactions).
    V1-V28 are already float. Just enforces Class as int.
    """
    filepath = Path(path) if path else RAW_DIR / "creditcard.csv"
    if not filepath.exists():
        raise FileNotFoundError(f"creditcard.csv not found at {filepath}.")

    df = pd.read_csv(filepath)
    df["Class"] = df["Class"].astype(int)

    print(f"[load_creditcard] Loaded {len(df):,} rows x {df.shape[1]} cols")
    return df