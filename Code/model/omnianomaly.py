from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class OmniWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, window_size: int, stride: int) -> None:
        self.data = torch.as_tensor(np.asarray(data, dtype=np.float32))
        self.window_size = int(window_size)
        self.starts = self._window_starts(len(self.data), self.window_size, int(stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> torch.Tensor:
        start = self.starts[index]
        return self.data[start : start + self.window_size]

    @staticmethod
    def _window_starts(length: int, window_size: int, stride: int) -> list[int]:
        if length < window_size:
            return []
        stride = max(stride, 1)
        starts = list(range(0, length - window_size + 1, stride))
        last = length - window_size
        if starts[-1] != last:
            starts.append(last)
        return starts


class OmniAnomalyNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 32,
        latent_dim: int = 8,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.gru = nn.GRU(
            input_size=self.n_features,
            hidden_size=self.hidden_dim,
            num_layers=int(num_layers),
            dropout=dropout if int(num_layers) > 1 else 0.0,
            batch_first=False,
        )
        self.encoder = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.PReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.PReLU(),
            nn.Linear(self.hidden_dim, 2 * self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.PReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.PReLU(),
            nn.Linear(self.hidden_dim, self.n_features),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        batch_size, window_size, _ = x.shape
        recurrent_out, _ = self.gru(x.transpose(0, 1).contiguous())
        encoded = self.encoder(recurrent_out)
        mu, logvar = torch.split(encoded, self.latent_dim, dim=-1)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        decoded = self.decoder(z).transpose(0, 1).contiguous()
        return (
            decoded,
            mu.transpose(0, 1).reshape(batch_size, window_size * self.latent_dim),
            logvar.transpose(0, 1).reshape(batch_size, window_size * self.latent_dim),
        )


class OmniAnomalyDetector:
    """TSB-AD style OmniAnomaly detector using a GRU-VAE reconstruction score."""

    def __init__(
        self,
        window_size: int = 100,
        stride: int = 1,
        hidden_dim: int = 32,
        latent_dim: int = 8,
        num_layers: int = 2,
        dropout: float = 0.0,
        beta: float = 0.01,
        epochs: int = 50,
        batch_size: int = 128,
        lr: float = 0.002,
        weight_decay: float = 1e-5,
        validation_size: float = 0.2,
        patience: int = 3,
        normalize: bool = True,
        scaler_type: str = "minmax",
        device: str | None = None,
        verbose: bool = True,
        random_state: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.beta = float(beta)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.scaler_type = str(scaler_type).lower()
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.random_state = int(random_state)

        self.scaler = self._make_scaler() if self.normalize else None
        self.model: OmniAnomalyNet | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "OmniAnomalyDetector":
        self._set_seed()
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        self.model = OmniAnomalyNet(
            n_features=train_data.shape[1],
            hidden_dim=self.hidden_dim,
            latent_dim=self.latent_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device_name)

        split = int((1 - self.validation_size) * len(train_data))
        split = min(max(split, self.window_size), len(train_data))
        train_series = train_data[:split]
        valid_series = train_data[split:]
        if len(valid_series) < self.window_size:
            valid_series = train_series

        train_loader = self._loader(train_series, shuffle=True)
        valid_loader = self._loader(valid_series, shuffle=False)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9)

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer)
            valid_loss = self._valid_epoch(valid_loader)
            scheduler.step()
            if self.verbose:
                print(f"OmniAnomaly Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.decision_scores_ = self.decision_function(data)
        return self

    def decision_function(self, data: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model has not been fitted")
        data = self._validate_series(data, fit=False)
        eval_data = self.scaler.transform(data) if self.scaler else data
        dataset = OmniWindowDataset(eval_data, window_size=self.window_size, stride=self.stride)
        if len(dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        window_errors = []
        self.model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False):
                batch = batch.to(self.device_name)
                reconstructed, _, _ = self.model(batch.float())
                errors = F.mse_loss(reconstructed, batch, reduction="none").mean(dim=-1)
                window_errors.append(errors.detach().cpu().numpy())
        window_errors = np.concatenate(window_errors, axis=0).astype(np.float64)
        return self._to_point_scores(window_errors, dataset.starts, len(data))

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            batch = batch.to(self.device_name)
            optimizer.zero_grad()
            reconstructed, mu, logvar = self.model(batch.float())
            loss, _, _ = self._loss(batch, reconstructed, mu, logvar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _valid_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device_name)
                reconstructed, mu, logvar = self.model(batch.float())
                loss, _, _ = self._loss(batch, reconstructed, mu, logvar)
                losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _loss(self, x: torch.Tensor, reconstructed: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor):
        mse = F.mse_loss(reconstructed, x, reduction="none").reshape(x.shape[0], -1).mean(dim=-1)
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        loss = torch.mean(mse + self.beta * kld)
        return loss, torch.mean(mse), torch.mean(kld)

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = OmniWindowDataset(data, window_size=self.window_size, stride=self.stride)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size:
            raise ValueError("series is shorter than omnianomaly_window_size")
        if fit:
            self.n_features_in_ = data.shape[1]
        elif data.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {data.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(data, copy=False)

    def _to_point_scores(self, window_errors: np.ndarray, starts: Iterable[int], point_count: int) -> np.ndarray:
        sums = np.zeros(point_count, dtype=np.float64)
        counts = np.zeros(point_count, dtype=np.float64)
        for start, errors in zip(starts, window_errors):
            start = int(start)
            end = start + self.window_size
            sums[start:end] += errors[: self.window_size]
            counts[start:end] += 1.0
        missing = counts == 0
        if np.any(missing):
            sums[missing] = float(np.mean(window_errors))
            counts[missing] = 1.0
        return sums / counts

    def _make_scaler(self):
        if self.scaler_type == "minmax":
            return MinMaxScaler()
        if self.scaler_type == "standard":
            return StandardScaler()
        raise ValueError("omnianomaly_scaler_type must be 'minmax' or 'standard'")

    def _set_seed(self) -> None:
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
