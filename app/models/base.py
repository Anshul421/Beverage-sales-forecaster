"""
Abstract base class for all forecasting models.
All models must implement fit() and predict() methods.
"""
from abc import ABC, abstractmethod
from typing import List, Tuple
import pandas as pd
import numpy as np


class BaseForecaster(ABC):
    """Abstract base forecaster interface."""

    def __init__(self):
        self._is_fitted = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the model name."""
        pass

    @abstractmethod
    def fit(self, dates: pd.DatetimeIndex, values: np.ndarray) -> None:
        """
        Fit the model on historical data.

        Args:
            dates: DatetimeIndex of historical dates (weekly frequency).
            values: numpy array of sales values.
        """
        pass

    @abstractmethod
    def predict(self, periods: int) -> List[Tuple[pd.Timestamp, float]]:
        """
        Predict future values.

        Args:
            periods: Number of periods (weeks) to forecast.

        Returns:
            List of (date, predicted_value) tuples.
        """
        pass

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def validate_fitted(self):
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} model has not been fitted yet.")
