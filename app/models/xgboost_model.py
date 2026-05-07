"""
XGBoost forecasting model with engineered time-series features.
Uses lag features, rolling statistics, and calendar features.
"""
import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple

from app.models.base import BaseForecaster

warnings.filterwarnings("ignore")


class XGBoostForecaster(BaseForecaster):
    """XGBoost model with time-series feature engineering."""

    # Lag periods
    LAG_PERIODS = [1, 7, 30]
    # Rolling window sizes (in weeks)
    ROLLING_WINDOWS = [4, 8, 12]

    def __init__(self):
        super().__init__()
        self._model = None
        self._last_date = None
        self._freq = "W-SUN"
        self._train_data = None  # store for recursive prediction
        self._feature_cols = None

    @property
    def name(self) -> str:
        return "XGBoost"

    @staticmethod
    def _create_features(df: pd.DataFrame) -> pd.DataFrame:
        """Create time-series features from a DataFrame with 'date' and 'value' columns."""
        df = df.copy()

        # Calendar features
        df["month"] = df["date"].dt.month
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
        df["quarter"] = df["date"].dt.quarter
        df["year"] = df["date"].dt.year
        df["day_of_year"] = df["date"].dt.dayofyear
        df["day_of_week"] = df["date"].dt.dayofweek

        # Holiday flag
        import holidays
        us_holidays = holidays.US()
        df["is_holiday"] = df["date"].apply(lambda d: 1 if d in us_holidays else 0)

        # Lag features
        for lag in XGBoostForecaster.LAG_PERIODS:
            df[f"lag_{lag}"] = df["value"].shift(lag)

        # Rolling statistics
        for window in XGBoostForecaster.ROLLING_WINDOWS:
            df[f"rolling_mean_{window}"] = df["value"].shift(1).rolling(window=window).mean()
            df[f"rolling_std_{window}"] = df["value"].shift(1).rolling(window=window).std()

        # Trend feature (index as proxy for time)
        df["trend"] = np.arange(len(df))

        return df

    def fit(self, dates: pd.DatetimeIndex, values: np.ndarray) -> None:
        """Fit XGBoost model on feature-engineered time series data."""
        from xgboost import XGBRegressor

        self._last_date = dates[-1]

        # Build dataframe
        df = pd.DataFrame({"date": dates, "value": values})
        df = self._create_features(df)

        # Store full data for recursive prediction
        self._train_data = pd.DataFrame({"date": dates, "value": values})

        # Drop rows with NaN from lag/rolling features
        df_clean = df.dropna()

        # Feature columns (everything except 'date' and 'value')
        self._feature_cols = [c for c in df_clean.columns if c not in ("date", "value")]

        X = df_clean[self._feature_cols].values
        y = df_clean["value"].values

        self._model = XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective="reg:squarederror",
            verbosity=0,
        )
        self._model.fit(X, y)
        self._is_fitted = True

    def predict(self, periods: int) -> List[Tuple[pd.Timestamp, float]]:
        """
        Generate forecasts using recursive multi-step prediction.
        Each step appends the prediction and uses it for the next step's features.
        """
        self.validate_fitted()

        # Start from the training data
        df = self._train_data.copy()
        predictions = []

        for i in range(periods):
            next_date = self._last_date + pd.Timedelta(weeks=i + 1)

            # Add a placeholder row for the next date
            new_row = pd.DataFrame({"date": [next_date], "value": [np.nan]})
            df = pd.concat([df, new_row], ignore_index=True)

            # Create features for the full dataset
            df_features = self._create_features(df)

            # Get the last row's features
            last_row = df_features.iloc[-1:]
            X_pred = last_row[self._feature_cols].values

            # Predict
            pred_value = max(0, float(self._model.predict(X_pred)[0]))
            predictions.append((next_date, pred_value))

            # Update the value for the next iteration
            df.iloc[-1, df.columns.get_loc("value")] = pred_value

        return predictions
