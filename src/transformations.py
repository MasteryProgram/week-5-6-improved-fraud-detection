"""
transformation.py
-----------------
Scaling, encoding, and class-imbalance handling.
Called from the feature-engineering notebook after all features are built.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def scale_numeric(
    df: pd.DataFrame,
    cols: list[str],
    method: str = "standard"
) -> tuple[pd.DataFrame, StandardScaler | MinMaxScaler]:
    """
    Fit a scaler on *cols* and return the transformed DataFrame + fitted scaler.
    method: 'standard' (zero mean, unit variance) or 'minmax' (0–1 range).
    Save the scaler object so you can apply the same transform to test data.
    """
    df = df.copy()
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    df[cols] = scaler.fit_transform(df[cols])
    print(f"[scale_numeric] Applied {method} scaling to {len(cols)} columns")
    return df, scaler


def encode_categoricals(
    df: pd.DataFrame,
    cols: list[str]
) -> pd.DataFrame:
    """
    One-hot encode the listed categorical columns.
    drop_first=True drops one dummy per group to avoid multicollinearity.
    """
    df = pd.get_dummies(df, columns=cols, drop_first=True)
    print(f"[encode_categoricals] Encoded {cols}. New shape: {df.shape}")
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple:
    """
    Stratified train/test split — preserves the fraud/legit ratio in both sets.
    Returns X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE to the TRAINING SET ONLY.
    SMOTE synthesises new minority-class samples by interpolating between
    existing fraud examples in feature space — it never copies real records.

    Why SMOTE over undersampling here:
    - Fraud_Data has ~150k rows; undersampling would discard most legit data.
    - SMOTE preserves all legitimate transactions and adds synthetic fraud ones.
    """
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"[apply_smote] Before: {dict(y_train.value_counts())}")
    print(f"[apply_smote] After : {dict(pd.Series(y_res).value_counts())}")
    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res)


def apply_undersample(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Random undersampling of the majority class — useful for creditcard.csv
    where the dataset is large enough that discarding rows is acceptable
    and SMOTE on 28 PCA features may not add meaningful signal.
    """
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    print(f"[apply_undersample] Before: {dict(y_train.value_counts())}")
    print(f"[apply_undersample] After : {dict(pd.Series(y_res).value_counts())}")
    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res)