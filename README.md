# Beverage Sales Forecasting Service

A production-style backend service that trains multiple forecasting models per US state, automatically selects the best performing model, and serves 8-week sales predictions via REST API.

## Features

- **Multi-Model Training**: Trains 4 forecasting algorithms (ARIMA, Exponential Smoothing, Prophet, XGBoost) per state
- **Auto Model Selection**: Compares models using MAPE and selects the best for each state
- **Data Preprocessing**: Handles missing dates, resamples to weekly frequency, interpolates gaps
- **REST API**: Serves predictions via FastAPI with interactive Swagger docs
- **43 US States**: Full coverage across all states in the dataset

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
python train.py
```
This trains all models for all 43 states and saves the best model per state.

### 3. Start API Server
```bash
uvicorn app.main:app --reload --port 8000
```

### 4. Access API
- **Swagger Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/api/health

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/train` | Train all models |
| `GET` | `/api/predictions/{state}` | Get forecast for a state |
| `GET` | `/api/predictions` | Get forecasts for all states |
| `GET` | `/api/models/{state}` | Get model info for a state |
| `GET` | `/api/models` | Get all model comparisons |
| `GET` | `/api/states` | List available states |
| `GET` | `/api/health` | Health check |

## Project Structure

```
Project/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Settings & constants
│   ├── models/              # Forecasting model implementations
│   │   ├── base.py          # Abstract base forecaster
│   │   ├── arima_model.py   # ARIMA (auto_arima)
│   │   ├── ets_model.py     # Exponential Smoothing
│   │   ├── prophet_model.py # Facebook Prophet
│   │   └── xgboost_model.py # XGBoost with lag features
│   ├── services/            # Business logic
│   │   ├── data_service.py  # Data loading & preprocessing
│   │   ├── training_service.py  # Training & model selection
│   │   └── prediction_service.py # Prediction serving
│   ├── api/
│   │   └── routes.py        # API endpoints
│   └── schemas/
│       └── schemas.py       # Pydantic models
├── data/                    # Dataset files
├── trained_models/          # Saved model artifacts
├── train.py                 # CLI training script
├── requirements.txt
└── README.md
```

## Models

| Model | Library | Strengths |
|-------|---------|-----------|
| **ARIMA** | pmdarima | Automatic order selection, handles trend |
| **Exponential Smoothing** | statsmodels | Trend + seasonal decomposition |
| **Prophet** | prophet | Robust to missing data, holidays |
| **XGBoost** | xgboost | Non-linear patterns, feature engineering |
