"""
Exponential Smoothing (Holt-Winters) forecasting model.
Uses statsmodels ExponentialSmoothing with automatic configuration.
"""
import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple

from app.models.base import BaseForecaster

warnings.filterwarnings("ignore")


class ETSForecaster(BaseForecaster):
    """Holt-Winters Exponential Smoothing model."""

    def __init__(self):
        super().__init__()
        self._model = None
        self._fitted_model = None
        self._last_date = None
        self._freq = "W-SUN"

    @property
    def name(self) -> str:
        return "ExponentialSmoothing"

    def fit(self, dates: pd.DatetimeIndex, values: np.ndarray) -> None:
        """Fit Exponential Smoothing model with trend and seasonal components."""
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        self._last_date = dates[-1]

        # Create a Series with proper datetime index
        series = pd.Series(values, index=dates)
        series = series.asfreq(self._freq)

        # Try multiplicative first (better for data with increasing variance),
        # fall back to additive if it fails
        seasonal_period = min(52, len(values) // 2)  # weekly seasonality, but cap it

        best_model = None
        best_aic = float("inf")

        for trend in ["add", "mul"]:
            for seasonal in ["add", "mul"]:
                try:
                    model = ExponentialSmoothing(
                        series,
                        trend=trend,
                        seasonal=seasonal,
                        seasonal_periods=seasonal_period,
                        initialization_method="estimated",
                    )
                    fitted = model.fit(optimized=True, remove_bias=True)
                    if fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_model = fitted
                except Exception:
                    continue

        # Fallback: simple model without seasonality
        if best_model is None:
            try:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal=None,
                    initialization_method="estimated",
                )
                best_model = model.fit(optimized=True)
            except Exception:
                # Last resort: no trend, no seasonal
                model = ExponentialSmoothing(
                    series,
                    trend=None,
                    seasonal=None,
                    initialization_method="estimated",
                )
                best_model = model.fit(optimized=True)

        self._fitted_model = best_model
        self._is_fitted = True

    def predict(self, periods: int) -> List[Tuple[pd.Timestamp, float]]:
        """Generate forecasts for the specified number of periods."""
        self.validate_fitted()

        forecast = self._fitted_model.forecast(periods)
        future_dates = pd.date_range(
            start=self._last_date + pd.Timedelta(weeks=1),
            periods=periods,
            freq=self._freq,
        )

        return [(date, max(0, float(val))) for date, val in zip(future_dates, forecast.values)]
