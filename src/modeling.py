import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, confusion_matrix, classification_report)


def evaluate_binary_classifier(y_true, y_pred, y_scores):
    """Return binary classification metrics including average precision."""
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_pr": average_precision_score(y_true, y_scores),
    }
    return metrics


def fit_logistic_regression(X_train, y_train, C=1.0, random_state=42):
    """Train a logistic regression baseline model."""
    model = LogisticRegression(
        C=C,
        solver="liblinear",
        class_weight="balanced",
        random_state=random_state,
        max_iter=1000,
    )
    model.fit(X_train, y_train)
    return model


def fit_random_forest(X_train, y_train, n_estimators=200, max_depth=10, random_state=42):
    """Train a random forest model with basic default hyperparameters."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def tune_random_forest(X_train, y_train, cv=3, random_state=42):
    """Basic hyperparameter tuning for Random Forest using grid search."""
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, None],
    }
    grid = GridSearchCV(
        RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        param_grid,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    print(f"[tune_random_forest] Best params: {grid.best_params_}")
    return grid.best_estimator_, grid.best_params_, grid.best_score_


def cross_validate_classifier(model, X, y, cv=5):
    """Perform stratified cross-validation and return mean/std metrics."""
    cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    metrics = {
        "auc_pr": [],
        "f1": [],
        "precision": [],
        "recall": [],
    }

    for train_idx, valid_idx in cv.split(X, y):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_valid)
        y_score = model.predict_proba(X_valid)[:, 1]

        fold_metrics = evaluate_binary_classifier(y_valid, y_pred, y_score)
        for name, value in fold_metrics.items():
            metrics[name].append(value)

    summary = {
        f"{k}_mean": np.mean(v) for k, v in metrics.items()
    }
    summary.update({
        f"{k}_std": np.std(v) for k, v in metrics.items()
    })
    return summary


def model_comparison_table(results):
    """Create a comparison table for multiple models."""
    return pd.DataFrame(results).T


def print_confusion_matrix(y_true, y_pred):
    """Print a confusion matrix summary for binary classification."""
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)
    print("Confusion matrix:\n", cm)
    print("\nClassification report:\n", report)
    return cm
