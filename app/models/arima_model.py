"""
ARIMA / SARIMA forecasting model.
Uses pmdarima's auto_arima for automatic order selection.
"""
import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple

from app.models.base import BaseForecaster

warnings.filterwarnings("ignore")


class ARIMAForecaster(BaseForecaster):
    """ARIMA model with automatic parameter selection."""

    def __init__(self):
        super().__init__()
        self._model = None
        self._last_date = None
        self._freq = "W-SUN"

    @property
    def name(self) -> str:
        return "ARIMA"

    def fit(self, dates: pd.DatetimeIndex, values: np.ndarray) -> None:
        """Fit ARIMA model using auto_arima for automatic order selection."""
        import pmdarima as pm

        self._last_date = dates[-1]

        # auto_arima automatically finds best (p,d,q) and seasonal (P,D,Q,m)
        self._model = pm.auto_arima(
            values,
            start_p=0, max_p=3,
            start_q=0, max_q=3,
            d=None,             # auto-detect differencing
            seasonal=False,     # disable seasonality to speed up and reduce size
            trace=False,
            error_action="ignore",
            suppress_warnings=True,
            stepwise=True,      # faster search
            n_fits=10,          # limit fits for speed
        )
        self._is_fitted = True

    def predict(self, periods: int) -> List[Tuple[pd.Timestamp, float]]:
        """Generate forecasts for the specified number of periods."""
        self.validate_fitted()

        forecast = self._model.predict(n_periods=periods)
        future_dates = pd.date_range(
            start=self._last_date + pd.Timedelta(weeks=1),
            periods=periods,
            freq=self._freq,
        )

        return [(date, max(0, float(val))) for date, val in zip(future_dates, forecast)]
