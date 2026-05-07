"""
Data Service — Handles loading, cleaning, resampling, and splitting the dataset.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple

from app.config import DATA_FILE, RESAMPLE_FREQ, TEST_SIZE, MIN_TRAIN_SIZE


def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load the cleaned dataset from Excel.

    Returns:
        DataFrame with columns: State, Date, Total, Category
    """
    filepath = filepath or DATA_FILE
    df = pd.read_excel(filepath)

    # Ensure Date is datetime
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True)

    # Sort by State and Date
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)

    return df


def resample_state_data(state_df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample a single state's data to weekly frequency.
    Handles missing dates by interpolation.

    Args:
        state_df: DataFrame for a single state with 'Date' and 'Total' columns.

    Returns:
        Resampled DataFrame with uniform weekly frequency.
    """
    ts = state_df.set_index("Date")["Total"]

    # Resample to weekly frequency, taking the mean for weeks with multiple entries
    ts_weekly = ts.resample(RESAMPLE_FREQ).mean()

    # Interpolate missing values (linear)
    ts_weekly = ts_weekly.interpolate(method="linear")

    # Forward-fill and back-fill any remaining NaNs at edges
    ts_weekly = ts_weekly.ffill().bfill()

    result = pd.DataFrame({
        "Date": ts_weekly.index,
        "Total": ts_weekly.values,
    })

    return result


def prepare_all_states(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Prepare data for all states — resample each to weekly frequency.

    Returns:
        Dictionary mapping state name -> resampled DataFrame.
    """
    states_data = {}
    for state in sorted(df["State"].unique()):
        state_df = df[df["State"] == state][["Date", "Total"]].copy()
        resampled = resample_state_data(state_df)

        if len(resampled) >= MIN_TRAIN_SIZE:
            states_data[state] = resampled
        else:
            print(f"  [SKIP] {state}: only {len(resampled)} weeks (need {MIN_TRAIN_SIZE}+)")

    return states_data


def train_test_split(
    state_df: pd.DataFrame, test_size: int = TEST_SIZE
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split state data into training and test sets.
    The last `test_size` weeks are used as the test set.

    Returns:
        (train_df, test_df) tuple.
    """
    train = state_df.iloc[:-test_size].copy()
    test = state_df.iloc[-test_size:].copy()
    return train, test


def get_states_list(df: pd.DataFrame = None) -> list:
    """Return sorted list of all states in the dataset."""
    if df is None:
        df = load_data()
    return sorted(df["State"].unique().tolist())
