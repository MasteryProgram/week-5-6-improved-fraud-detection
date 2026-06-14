import numpy as np
import pandas as pd


def ip_to_int(ip_value):
    """Convert an IPv4 address to a 32-bit integer.

    Handles dotted-decimal strings as well as numeric values loaded from CSV.
    Returns np.nan for malformed or missing values.
    """
    if pd.isna(ip_value):
        return np.nan

    if isinstance(ip_value, str):
        parts = ip_value.strip().split(".")
        if len(parts) != 4:
            return np.nan
        try:
            parts = [int(part) for part in parts]
        except ValueError:
            return np.nan
        if any(part < 0 or part > 255 for part in parts):
            return np.nan
        return np.int64(parts[0] * 16777216 + parts[1] * 65536 + parts[2] * 256 + parts[3])

    if isinstance(ip_value, (int, np.integer)):
        return np.int64(ip_value)

    if isinstance(ip_value, (float, np.floating)):
        if np.isnan(ip_value):
            return np.nan
        return np.int64(np.floor(ip_value))

    try:
        return np.int64(int(ip_value))
    except Exception:
        return np.nan


def convert_ip_column(df: pd.DataFrame,
                      col: str = "ip_address",
                      ip_int_col: str = "ip_int") -> pd.DataFrame:
    """Add an integer IP column for range-based geolocation lookup."""
    df = df.copy()
    df[ip_int_col] = df[col].apply(ip_to_int)
    failed = int(df[ip_int_col].isna().sum())
    print(f"[convert_ip_column] Converted '{col}' -> '{ip_int_col}'. Failed conversions: {failed:,}")
    return df


def prepare_ip_df_bounds(ip_df: pd.DataFrame,
                          lower: str = "lower_bound_ip_address",
                          upper: str = "upper_bound_ip_address") -> pd.DataFrame:
    """Ensure IP range boundary columns are integer dtype and sorted by lower bound.

    Returns a new DataFrame sorted by `lower` with integer bounds.
    """
    ip_df = ip_df.copy()
    ip_df[lower] = ip_df[lower].astype('int64')
    ip_df[upper] = ip_df[upper].astype('int64')
    ip_df = ip_df.sort_values(lower).reset_index(drop=True)
    return ip_df


def map_ip_to_country(df: pd.DataFrame,
                      ip_df: pd.DataFrame,
                      ip_int_col: str = 'ip_int',
                      lower: str = "lower_bound_ip_address",
                      upper: str = "upper_bound_ip_address",
                      country_col: str = 'country') -> pd.DataFrame:
    """Map integer IP addresses in `df[ip_int_col]` to countries using `ip_df` ranges.

    This uses a vectorized merge_asof to find the candidate range for each IP
    and labels any IP not falling within a matched range as 'Unknown'.
    Returns a new DataFrame with `country_col` populated.
    """
    df = df.copy()

    if ip_int_col not in df.columns:
        df[ip_int_col] = df['ip_address'].apply(ip_to_int)

    ip_df_sorted = prepare_ip_df_bounds(ip_df, lower=lower, upper=upper)

    left = df.reset_index().sort_values(ip_int_col)
    right = ip_df_sorted.sort_values(lower)

    merged = pd.merge_asof(
        left,
        right,
        left_on=ip_int_col,
        right_on=lower,
        direction='backward',
        suffixes=(None, '_ip')
    )

    def _resolve_country(row):
        if pd.isna(row.get(upper)):
            return 'Unknown'
        try:
            return row['country'] if row[ip_int_col] <= row[upper] else 'Unknown'
        except Exception:
            return 'Unknown'

    merged[country_col] = merged.apply(_resolve_country, axis=1)
    merged = merged.set_index('index')
    df[country_col] = merged[country_col]
    return df


__all__ = [
    'ip_to_int',
    'convert_ip_column',
    'prepare_ip_df_bounds',
    'map_ip_to_country',
]
