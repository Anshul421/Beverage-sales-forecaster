"""
Training Service — Trains all models per state, evaluates, and selects the best one.
"""
import os
import json
import time
import warnings
import traceback
import numpy as np
import pandas as pd
import joblib
from typing import Dict, List, Any

from app.config import (
    MODEL_DIR, FORECAST_HORIZON, TEST_SIZE,
    MODEL_ARIMA, MODEL_ETS, MODEL_PROPHET, MODEL_XGBOOST, MODEL_LSTM,
    PRIMARY_METRIC,
)
from app.models.base import BaseForecaster
from app.models.arima_model import ARIMAForecaster
from app.models.ets_model import ETSForecaster
from app.models.xgboost_model import XGBoostForecaster
from app.models.lstm_model import LSTMForecaster
from app.services.data_service import load_data, prepare_all_states, train_test_split

warnings.filterwarnings("ignore")


def _get_model_instances() -> List[BaseForecaster]:
    """Create instances of all available forecasting models."""
    models = [
        ARIMAForecaster(),
        ETSForecaster(),
        XGBoostForecaster(),
        LSTMForecaster(),
    ]

    # Try to import Prophet — may fail on some systems
    try:
        from app.models.prophet_model import ProphetForecaster
        models.append(ProphetForecaster())
    except ImportError:
        print("  [WARN] Prophet not available, skipping.")

    return models


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Compute forecast evaluation metrics."""
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))

    # MAPE — handle zero values
    mask = actual != 0
    if mask.sum() > 0:
        mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)
    else:
        mape = float("inf")

    return {"RMSE": round(rmse, 2), "MAE": round(mae, 2), "MAPE": round(mape, 4)}


def train_state(
    state: str,
    state_df: pd.DataFrame,
    test_size: int = TEST_SIZE,
) -> Dict[str, Any]:
    """
    Train all models for a single state, evaluate on test set, and select the best.

    Returns:
        Dictionary with model comparison results and best model info.
    """
    train_df, test_df = train_test_split(state_df, test_size)

    train_dates = pd.DatetimeIndex(train_df["Date"])
    train_values = train_df["Total"].values
    test_values = test_df["Total"].values

    results = {}
    best_model = None
    best_metric = float("inf")
    best_model_name = None

    models = _get_model_instances()

    for model in models:
        model_name = model.name
        try:
            # Train on training data
            start_time = time.time()
            model.fit(train_dates, train_values)
            train_time = round(time.time() - start_time, 2)

            # Predict on test period
            predictions = model.predict(test_size)
            pred_values = np.array([p[1] for p in predictions])

            # Compute metrics
            metrics = _compute_metrics(test_values, pred_values)
            metrics["train_time_seconds"] = train_time

            results[model_name] = {
                "metrics": metrics,
                "status": "success",
            }

            # Check if this is the best model
            metric_val = metrics[PRIMARY_METRIC]
            if metric_val < best_metric:
                best_metric = metric_val
                best_model = model
                best_model_name = model_name

        except Exception as e:
            results[model_name] = {
                "metrics": None,
                "status": "failed",
                "error": str(e),
            }
            print(f"    [{model_name}] FAILED: {e}")

    if best_model is None:
        raise RuntimeError(f"All models failed for state: {state}")

    # Re-train the best model on FULL data
    full_dates = pd.DatetimeIndex(state_df["Date"])
    full_values = state_df["Total"].values

    best_model_fresh = _get_model_by_name(best_model_name)
    best_model_fresh.fit(full_dates, full_values)

    # Save the best model
    model_path = os.path.join(MODEL_DIR, f"{state.replace(' ', '_')}_model.pkl")
    joblib.dump(best_model_fresh, model_path)

    return {
        "state": state,
        "best_model": best_model_name,
        "best_metric_value": best_metric,
        "primary_metric": PRIMARY_METRIC,
        "model_comparison": results,
        "model_path": model_path,
    }


def _get_model_by_name(name: str) -> BaseForecaster:
    """Create a fresh model instance by name."""
    if name == MODEL_ARIMA:
        return ARIMAForecaster()
    elif name == MODEL_ETS:
        return ETSForecaster()
    elif name == MODEL_PROPHET:
        from app.models.prophet_model import ProphetForecaster
        return ProphetForecaster()
    elif name == MODEL_XGBOOST:
        return XGBoostForecaster()
    elif name == MODEL_LSTM:
        return LSTMForecaster()
    else:
        raise ValueError(f"Unknown model: {name}")


def train_all_states(data_filepath: str = None) -> Dict[str, Any]:
    """
    Train models for all states and save results.

    Returns:
        Dictionary with training results for all states.
    """
    print("=" * 60)
    print("FORECASTING MODEL TRAINING PIPELINE")
    print("=" * 60)

    # Load and prepare data
    print("\n[1/3] Loading and preprocessing data...")
    df = load_data(data_filepath)
    states_data = prepare_all_states(df)
    print(f"  Prepared {len(states_data)} states")

    # Train models for each state
    print(f"\n[2/3] Training models for each state...")
    all_results = {}
    total = len(states_data)

    for i, (state, state_df) in enumerate(states_data.items(), 1):
        print(f"\n  [{i}/{total}] Training: {state} ({len(state_df)} weeks)...")
        try:
            result = train_state(state, state_df)
            all_results[state] = result
            best = result["best_model"]
            metric = result["best_metric_value"]
            print(f"    Best: {best} ({PRIMARY_METRIC}={metric})")
        except Exception as e:
            print(f"    FAILED: {e}")
            all_results[state] = {"state": state, "status": "failed", "error": str(e)}

    # Save summary
    print(f"\n[3/3] Saving training summary...")
    summary_path = os.path.join(MODEL_DIR, "training_summary.json")

    # Create a serializable summary
    summary = {}
    for state, result in all_results.items():
        if "error" in result and "best_model" not in result:
            summary[state] = {"status": "failed", "error": result["error"]}
        else:
            summary[state] = {
                "best_model": result["best_model"],
                "best_metric_value": result["best_metric_value"],
                "primary_metric": result["primary_metric"],
                "model_comparison": result["model_comparison"],
            }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  Summary saved to: {summary_path}")

    # Print final report
    successful = sum(1 for r in all_results.values() if "best_model" in r)
    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE: {successful}/{total} states successful")
    print(f"{'=' * 60}")

    # Model selection distribution
    model_counts = {}
    for r in all_results.values():
        if "best_model" in r:
            model_counts[r["best_model"]] = model_counts.get(r["best_model"], 0) + 1

    print("\nBest model distribution:")
    for model, count in sorted(model_counts.items(), key=lambda x: -x[1]):
        print(f"  {model}: {count} states")

    return all_results
