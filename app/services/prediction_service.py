"""
Prediction Service — Loads trained models and generates forecasts.
"""
import os
import json
from typing import Dict, Any, Optional

import joblib
import pandas as pd

from app.config import MODEL_DIR, FORECAST_HORIZON
from app.models.base import BaseForecaster


# Cache for loaded models
_model_cache: Dict[str, BaseForecaster] = {}
_training_summary: Optional[Dict[str, Any]] = None


def _load_training_summary() -> Dict[str, Any]:
    """Load the training summary from disk."""
    global _training_summary
    if _training_summary is None:
        summary_path = os.path.join(MODEL_DIR, "training_summary.json")
        if not os.path.exists(summary_path):
            raise FileNotFoundError(
                "Training summary not found. Please run training first: POST /api/train"
            )
        with open(summary_path, "r") as f:
            _training_summary = json.load(f)
    return _training_summary


def _load_model(state: str) -> BaseForecaster:
    """Load a trained model for a specific state from disk."""
    if state in _model_cache:
        return _model_cache[state]

    model_path = os.path.join(MODEL_DIR, f"{state.replace(' ', '_')}_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found for state: {state}. Please run training first."
        )

    model = joblib.load(model_path)
    _model_cache[state] = model
    return model


def get_prediction(state: str, periods: int = FORECAST_HORIZON) -> Dict[str, Any]:
    """
    Get forecast predictions for a specific state.

    Returns:
        Dictionary with state name, model info, and predictions.
    """
    summary = _load_training_summary()

    if state not in summary:
        raise ValueError(f"State '{state}' not found. Available states: {list(summary.keys())}")

    state_info = summary[state]
    if state_info.get("status") == "failed":
        raise RuntimeError(f"Training failed for state {state}: {state_info.get('error')}")

    model = _load_model(state)
    predictions = model.predict(periods)

    return {
        "state": state,
        "model_used": state_info["best_model"],
        "forecast_horizon_weeks": periods,
        "predictions": [
            {
                "date": date.strftime("%Y-%m-%d"),
                "week_number": i + 1,
                "predicted_sales": round(value, 2),
            }
            for i, (date, value) in enumerate(predictions)
        ],
    }


def get_all_predictions(periods: int = FORECAST_HORIZON) -> Dict[str, Any]:
    """Get forecast predictions for all states."""
    summary = _load_training_summary()
    all_predictions = {}

    for state in summary:
        try:
            all_predictions[state] = get_prediction(state, periods)
        except Exception as e:
            all_predictions[state] = {
                "state": state,
                "status": "error",
                "error": str(e),
            }

    return all_predictions


def get_model_info(state: str) -> Dict[str, Any]:
    """Get model comparison info for a specific state."""
    summary = _load_training_summary()

    if state not in summary:
        raise ValueError(f"State '{state}' not found.")

    return {"state": state, **summary[state]}


def get_all_models_info() -> Dict[str, Any]:
    """Get model comparison info for all states."""
    summary = _load_training_summary()
    return summary


def get_available_states() -> list:
    """Get list of states with trained models."""
    summary = _load_training_summary()
    return sorted(summary.keys())


def clear_cache():
    """Clear the model cache (used after retraining)."""
    global _model_cache, _training_summary
    _model_cache = {}
    _training_summary = None
