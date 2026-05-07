"""
Facebook Prophet forecasting model.
Handles seasonality, holidays, and irregular data well.
"""
import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple

from app.models.base import BaseForecaster

warnings.filterwarnings("ignore")


class ProphetForecaster(BaseForecaster):
    """Facebook Prophet forecasting model."""

    def __init__(self):
        super().__init__()
        self._model = None
        self._last_date = None
        self._freq = "W-SUN"

    @property
    def name(self) -> str:
        return "Prophet"

    def fit(self, dates: pd.DatetimeIndex, values: np.ndarray) -> None:
        """Fit Prophet model with yearly and weekly seasonality."""
        from prophet import Prophet

        self._last_date = dates[-1]

        # Prophet requires a DataFrame with 'ds' and 'y' columns
        prophet_df = pd.DataFrame({
            "ds": dates,
            "y": values,
        })

        self._model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,   # data is already weekly aggregated
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.05,  # regularization
            interval_width=0.95,
        )

        # Suppress Prophet's verbose output
        self._model.fit(prophet_df)
        self._is_fitted = True

    def predict(self, periods: int) -> List[Tuple[pd.Timestamp, float]]:
        """Generate forecasts for the specified number of periods."""
        self.validate_fitted()

        future = self._model.make_future_dataframe(periods=periods, freq="W-SUN")
        forecast = self._model.predict(future)

        # Get only the future predictions (last `periods` rows)
        future_forecast = forecast.tail(periods)
        results = []
        for _, row in future_forecast.iterrows():
            date = pd.Timestamp(row["ds"])
            value = max(0, float(row["yhat"]))
            results.append((date, value))

        return results
