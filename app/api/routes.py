"""
API Routes — REST API endpoints for the forecasting service.
"""
import os
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query

from app.config import MODEL_DIR, FORECAST_HORIZON
from app.schemas.schemas import (
    StatePredictionResponse,
    AllPredictionsResponse,
    StateModelInfoResponse,
    TrainingResponse,
    StatesListResponse,
    HealthResponse,
)
from app.services import prediction_service
from app.services.training_service import train_all_states

router = APIRouter(prefix="/api", tags=["Forecasting"])


# ── Training ──

@router.post("/train", response_model=TrainingResponse)
async def trigger_training():
    """
    Train all forecasting models for all states.
    Compares ARIMA, Exponential Smoothing, Prophet, and XGBoost,
    then selects the best model per state based on MAPE.
    """
    try:
        # Clear cache before retraining
        prediction_service.clear_cache()

        results = train_all_states()

        # Count successes and failures
        successful = {k: v for k, v in results.items() if "best_model" in v}
        failed = {k: v for k, v in results.items() if "best_model" not in v}

        # Model distribution
        model_dist = {}
        for r in successful.values():
            model_dist[r["best_model"]] = model_dist.get(r["best_model"], 0) + 1

        return TrainingResponse(
            status="completed",
            message=f"Training completed for {len(successful)} states.",
            states_trained=len(successful),
            states_failed=len(failed),
            model_distribution=model_dist,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Predictions ──

@router.get("/predictions/{state}", response_model=StatePredictionResponse)
async def get_state_prediction(
    state: str,
    weeks: int = Query(default=FORECAST_HORIZON, ge=1, le=52, description="Weeks to forecast"),
):
    """Get 8-week (or custom) sales forecast for a specific state."""
    try:
        result = prediction_service.get_prediction(state, weeks)
        return StatePredictionResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions", response_model=AllPredictionsResponse)
async def get_all_predictions(
    weeks: int = Query(default=FORECAST_HORIZON, ge=1, le=52, description="Weeks to forecast"),
):
    """Get 8-week sales forecast for all states."""
    try:
        results = prediction_service.get_all_predictions(weeks)
        return AllPredictionsResponse(
            total_states=len(results),
            predictions=results,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Model Info ──

@router.get("/models/{state}", response_model=StateModelInfoResponse)
async def get_state_model_info(state: str):
    """Get best model info and comparison metrics for a specific state."""
    try:
        result = prediction_service.get_model_info(state)
        return StateModelInfoResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models")
async def get_all_models_info():
    """Get model comparison results for all states."""
    try:
        return prediction_service.get_all_models_info()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Utilities ──

@router.get("/states", response_model=StatesListResponse)
async def get_states():
    """List all states with trained models."""
    try:
        states = prediction_service.get_available_states()
        return StatesListResponse(total=len(states), states=states)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    models_exist = os.path.exists(os.path.join(MODEL_DIR, "training_summary.json"))
    return HealthResponse(
        status="healthy",
        service="Beverage Sales Forecasting API",
        models_loaded=models_exist,
    )
