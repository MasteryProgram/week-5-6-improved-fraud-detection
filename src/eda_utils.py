"""
eda_utils.py
------------
Reusable EDA plotting and summary functions.
Notebooks import these to keep cells concise and visuals consistent.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
FRAUD_PALETTE = {0: "#164797", 1: "#D6570E", "0": "#164797", "1": "#D6570E"}  # blue = legit, orange = fraud


# ── CLASS IMBALANCE ───────────────────────────────────────────────────────────

def plot_class_imbalance(df, target_col, title="Class Distribution", labels=None):
    """
    Side-by-side bar chart (counts) and pie chart (proportions).
    Prints the imbalance ratio as well.
    """
    if labels is None:
        labels = {0: "Legitimate (0)", 1: "Fraud (1)", "0": "Legitimate (0)", "1": "Fraud (1)"}

    counts = df[target_col].value_counts().sort_index()
    pct = counts / counts.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    bars = axes[0].bar(
        [labels.get(k, k) for k in counts.index],
        counts.values,
        color=[FRAUD_PALETTE.get(k, "grey") for k in counts.index],
        edgecolor="white"
    )
    axes[0].set_ylabel("Count")
    axes[0].set_title("Transaction Counts")
    for bar, val in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{val:,}", ha="center", va="bottom", fontsize=10
        )
    axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}")
    )

    axes[1].pie(
        pct.values,
        labels=[f"{labels.get(k, k)}\n{p:.2f}%" for k, p in zip(pct.index, pct.values)],
        colors=[FRAUD_PALETTE.get(k, "grey") for k in pct.index],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5}
    )
    axes[1].set_title("Class Proportions")

    plt.tight_layout()

    print(f"\nClass distribution — {title}")
    for k in counts.index:
        print(f"  {labels.get(k, k)}: {counts[k]:,}  ({pct[k]:.3f}%)")
    print(f"  Imbalance ratio: 1 : {counts[0] / counts[1]:.0f}")
    return fig


# ── UNIVARIATE ────────────────────────────────────────────────────────────────

def plot_numeric_distributions(df, cols, target_col, ncols=3):
    """
    Grid of overlapping histograms per numeric column, coloured by class.
    Each subplot shows fraud vs legit density so shapes can be compared.
    """
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), constrained_layout=True)
    axes = axes.flatten()

    for i, col in enumerate(cols):
        for cls, color in FRAUD_PALETTE.items():
            subset = df[df[target_col] == cls][col].dropna()
            axes[i].hist(
                subset, bins=40, alpha=0.55, color=color,
                label="Fraud" if cls == 1 else "Legit", density=True
            )
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Density")
        axes[i].legend(fontsize=8)
        axes[i].grid(alpha=0.2)

    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Numeric Feature Distributions by Class", fontsize=14, fontweight="bold")
    return fig


# plot categorical fraud for time and amount
def plot_numeric_distributions_time_amount(df, cols, target_col, ncols=3):
    """
    Side-by-side histograms for Time and Amount with class overlay.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)
    palette = {0: "#4C72B0", 1: "#DD8452"}

    for ax, col, xlim in zip(axes, cols, [None, 500]):
        for cls, color in palette.items():
            subset = df[df[target_col] == cls][col].dropna()
            ax.hist(
                subset,
                bins=50,
                alpha=0.6,
                color=color,
                label="Fraud" if cls == 1 else "Legit",
                density=True,
                edgecolor="white",
                linewidth=0.5,
            )
        if xlim:
            ax.set_xlim(0, xlim)
        ax.set_title(col, fontsize=12)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)

    plt.suptitle("Time and Amount Distributions by Class", fontsize=14, fontweight="bold")
    return fig

def plot_categorical_fraud_rate(df, col, target_col, top_n=15, title=None):
    """
    Horizontal bar chart of fraud rate (%) per category level.
    Sorted by fraud rate so the riskiest categories are immediately visible.
    Shows transaction count alongside each bar for context.
    """

    summary = (
        df.groupby(col)[target_col]
        .agg(["sum", "count"])
        .rename(columns={"sum": "fraud", "count": "total"})
    )
    summary["fraud_rate"] = summary["fraud"] / summary["total"] * 100
    summary = summary.nlargest(top_n, "total").sort_values("fraud_rate")

    fig, ax = plt.subplots(figsize=(10, max(4, len(summary) * 0.55)))
    bars = ax.barh(
        summary.index.astype(str),
        summary["fraud_rate"],
        color="#DD8452",
        edgecolor="white",
        height=0.65,
    )
    ax.set_xlabel("Fraud Rate (%)")
    ax.set_title(title or f"Fraud Rate by {col}", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)

    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{row['fraud_rate']:.1f}%  (n={int(row['total']):,})",
            va="center",
            fontsize=8,
        )

    plt.tight_layout()
    return fig




# ── BIVARIATE / CORRELATION ───────────────────────────────────────────────────

def plot_correlation_heatmap(df, cols=None, title="Correlation Matrix"):
    """
    Heatmap of Pearson correlations for the given columns.
    Upper triangle is masked to avoid redundancy.
    Useful for the credit card dataset to see which PCA components
    correlate most with Class and with each other.
    """
    data = df[cols] if cols else df.select_dtypes(include=np.number)
    corr = data.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(min(20, len(corr) + 2), min(18, len(corr))))
    sns.heatmap(
        corr, mask=mask,
        annot=len(corr) <= 12, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.4, ax=ax,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_target_correlation_bar(df, target_col, top_n=20, title="Feature Correlation with Target"):
    """
    Horizontal bar chart of absolute Pearson correlation of each feature with the target.
    Quick first-pass for spotting which features have the most linear signal.
    """
    numeric = df.select_dtypes(include=np.number)
    corr = numeric.corr()[target_col].drop(target_col).abs().sort_values(ascending=False)
    corr = corr.head(top_n)

    fig, ax = plt.subplots(figsize=(10, max(4, len(corr) * 0.4)))
    ax.barh(corr.index[::-1], corr.values[::-1], color="#4C72B0", edgecolor="white")
    ax.set_xlabel("|Pearson r| with target")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    return fig


# ── GEOLOCATION ───────────────────────────────────────────────────────────────

def plot_fraud_by_country(df, target_col="class", top_n=20):
    """
    Two-panel plot:
    - Left:  total transaction volume per country (top N)
    - Right: fraud rate (%) per country (same top N by volume)

    We rank by volume first, then show fraud rate for those countries —
    this avoids tiny countries with 2 transactions and 100% fraud rate
    dominating the chart.
    """
    summary = (
        df.groupby("country")[target_col]
        .agg(["sum", "count"])
        .rename(columns={"sum": "fraud", "count": "total"})
    )
    summary["fraud_rate"] = summary["fraud"] / summary["total"] * 100
    top = summary.nlargest(top_n, "total")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    top_vol = top.sort_values("total")
    axes[0].barh(top_vol.index, top_vol["total"], color="#4C72B0", edgecolor="white")
    axes[0].set_xlabel("Transaction Count")
    axes[0].set_title(f"Top {top_n} Countries by Volume", fontweight="bold")

    top_rate = top.sort_values("fraud_rate")
    axes[1].barh(top_rate.index, top_rate["fraud_rate"], color="#DD8452", edgecolor="white")
    axes[1].set_xlabel("Fraud Rate (%)")
    axes[1].set_title(f"Fraud Rate — Top {top_n} Countries by Volume", fontweight="bold")

    plt.suptitle("Country-Level Fraud Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()

    print("\nTop 10 countries by fraud rate (min 50 transactions):")
    filtered = summary[summary["total"] >= 50].nlargest(10, "fraud_rate")
    print(filtered[["total", "fraud", "fraud_rate"]].to_string())
    return fig