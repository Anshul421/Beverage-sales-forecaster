"""
Pydantic schemas for API request/response models.
"""
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
from datetime import datetime


# ── Prediction Schemas ──

class PredictionPoint(BaseModel):
    """A single prediction data point."""
    date: str
    week_number: int
    predicted_sales: float


class StatePredictionResponse(BaseModel):
    """Prediction response for a single state."""
    state: str
    model_used: str
    forecast_horizon_weeks: int
    predictions: List[PredictionPoint]


class AllPredictionsResponse(BaseModel):
    """Prediction response for all states."""
    total_states: int
    predictions: Dict[str, Any]


# ── Model Info Schemas ──

class MetricsResponse(BaseModel):
    """Evaluation metrics for a model."""
    RMSE: Optional[float] = None
    MAE: Optional[float] = None
    MAPE: Optional[float] = None
    train_time_seconds: Optional[float] = None


class ModelResultResponse(BaseModel):
    """Result for a single model on a single state."""
    metrics: Optional[MetricsResponse] = None
    status: str
    error: Optional[str] = None


class StateModelInfoResponse(BaseModel):
    """Model comparison info for a single state."""
    state: str
    best_model: str
    best_metric_value: float
    primary_metric: str
    model_comparison: Dict[str, ModelResultResponse]


# ── Training Schemas ──

class TrainingResponse(BaseModel):
    """Response after triggering training."""
    status: str
    message: str
    states_trained: int
    states_failed: int
    model_distribution: Dict[str, int]


# ── General Schemas ──

class StatesListResponse(BaseModel):
    """List of available states."""
    total: int
    states: List[str]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    models_loaded: bool


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: str
