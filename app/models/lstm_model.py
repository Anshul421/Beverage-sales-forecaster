"""
LSTM (Long Short-Term Memory) forecasting model using PyTorch.
"""
import warnings
import pandas as pd
import numpy as np
from typing import List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

from app.models.base import BaseForecaster

warnings.filterwarnings("ignore")

class LSTMNet(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(LSTMNet, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class LSTMForecaster(BaseForecaster):
    def __init__(self, sequence_length=12, epochs=50, batch_size=16):
        super().__init__()
        self._model = None
        self._scaler = MinMaxScaler()
        self._last_date = None
        self._train_data = None
        self.sequence_length = sequence_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def name(self) -> str:
        return "LSTM"

    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
            y.append(data[i + self.sequence_length])
        return np.array(X), np.array(y)

    def fit(self, dates: pd.DatetimeIndex, values: np.ndarray) -> None:
        self._last_date = dates[-1]
        
        # Scale data
        scaled_values = self._scaler.fit_transform(values.reshape(-1, 1))
        self._train_data = scaled_values.flatten()
        
        if len(scaled_values) <= self.sequence_length:
            # Not enough data for sequence length, fallback to simple model or padding
            # Pad with first value
            pad_size = self.sequence_length - len(scaled_values) + 1
            padded = np.pad(scaled_values.flatten(), (pad_size, 0), mode='edge')
            scaled_values = padded.reshape(-1, 1)

        X, y = self._create_sequences(scaled_values)
        
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y, dtype=torch.float32).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        self._model = LSTMNet().to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=0.01)
        
        self._model.train()
        for epoch in range(self.epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self._model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
        self._is_fitted = True

    def predict(self, periods: int) -> List[Tuple[pd.Timestamp, float]]:
        self.validate_fitted()
        self._model.eval()
        
        predictions = []
        current_seq = self._train_data[-self.sequence_length:].copy()
        
        with torch.no_grad():
            for i in range(periods):
                next_date = self._last_date + pd.Timedelta(weeks=i + 1)
                
                # Prepare sequence
                seq_tensor = torch.tensor(current_seq, dtype=torch.float32).view(1, -1, 1).to(self.device)
                
                # Predict
                pred_scaled = self._model(seq_tensor).cpu().numpy()[0, 0]
                
                # Inverse transform
                pred_value = self._scaler.inverse_transform([[pred_scaled]])[0, 0]
                pred_value = max(0, float(pred_value))
                
                predictions.append((next_date, pred_value))
                
                # Update sequence for next prediction
                current_seq = np.append(current_seq[1:], pred_scaled)
                
        return predictions
