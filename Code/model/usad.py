from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class USADWindowDataset(Dataset):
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


class USADAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_ratio: float) -> None:
        super().__init__()
        hidden_dim = max(int(input_dim * hidden_ratio), latent_dim * 2, 8)
        mid_dim = max(hidden_dim // 2, latent_dim, 4)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder1 = nn.Sequential(
            nn.Linear(latent_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(latent_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        w1 = self.decoder1(z)
        w2 = self.decoder2(z)
        w3 = self.decoder2(self.encoder(w1))
        return w1, w2, w3


class USADDetector:
    """USAD detector with adversarially trained autoencoders."""

    def __init__(
        self,
        window_size: int = 100,
        stride: int = 1,
        latent_dim: int | None = None,
        hidden_ratio: float = 0.5,
        alpha: float = 0.5,
        beta: float = 0.5,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 0.001,
        validation_size: float = 0.2,
        patience: int = 5,
        normalize: bool = True,
        scaler_type: str = "minmax",
        device: str | None = None,
        verbose: bool = True,
        random_state: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.latent_dim = latent_dim
        self.hidden_ratio = float(hidden_ratio)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.scaler_type = str(scaler_type).lower()
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.random_state = int(random_state)

        self.scaler = self._make_scaler() if self.normalize else None
        self.model: USADAutoencoder | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "USADDetector":
        self._set_seed()
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        input_dim = train_data.shape[1] * self.window_size
        latent_dim = int(self.latent_dim or max(input_dim // 5, 1))
        self.model = USADAutoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_ratio=self.hidden_ratio,
        ).to(self.device_name)

        split = int((1 - self.validation_size) * len(train_data))
        split = min(max(split, self.window_size), len(train_data))
        train_series = train_data[:split]
        valid_series = train_data[split:]
        if len(valid_series) < self.window_size:
            valid_series = train_series

        train_loader = self._loader(train_series, shuffle=True)
        valid_loader = self._loader(valid_series, shuffle=False)
        optimizer1 = optim.Adam(
            list(self.model.encoder.parameters()) + list(self.model.decoder1.parameters()),
            lr=self.lr,
        )
        optimizer2 = optim.Adam(
            list(self.model.encoder.parameters()) + list(self.model.decoder2.parameters()),
            lr=self.lr,
        )

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer1, optimizer2, epoch)
            valid_loss = self._valid_epoch(valid_loader, epoch)
            if self.verbose:
                print(f"USAD Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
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
        dataset = USADWindowDataset(eval_data, window_size=self.window_size, stride=self.stride)
        if len(dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        window_scores = []
        self.model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False):
                flat = batch.to(self.device_name).reshape(batch.shape[0], -1)
                w1, _, w3 = self.model(flat.float())
                score = self.alpha * (flat - w1).pow(2) + self.beta * (flat - w3).pow(2)
                score = score.reshape(batch.shape[0], self.window_size, -1).mean(dim=-1)
                window_scores.append(score.detach().cpu().numpy())
        window_scores = np.concatenate(window_scores, axis=0).astype(np.float64)
        return self._to_point_scores(window_scores, dataset.starts, len(data))

    def _train_epoch(
        self,
        loader: DataLoader,
        optimizer1: optim.Optimizer,
        optimizer2: optim.Optimizer,
        epoch: int,
    ) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            x = batch.to(self.device_name).reshape(batch.shape[0], -1).float()
            w1, w2, w3 = self.model(x)

            optimizer1.zero_grad()
            loss1 = (1.0 / epoch) * F.mse_loss(w1, x) + (1.0 - 1.0 / epoch) * F.mse_loss(w3, x)
            loss1.backward()
            optimizer1.step()

            w1, w2, w3 = self.model(x)
            optimizer2.zero_grad()
            loss2 = (1.0 / epoch) * F.mse_loss(w2, x) - (1.0 - 1.0 / epoch) * F.mse_loss(w3, x)
            loss2.backward()
            optimizer2.step()

            losses.append(float((loss1 + loss2).detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _valid_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                x = batch.to(self.device_name).reshape(batch.shape[0], -1).float()
                w1, w2, w3 = self.model(x)
                loss1 = (1.0 / epoch) * F.mse_loss(w1, x) + (1.0 - 1.0 / epoch) * F.mse_loss(w3, x)
                loss2 = (1.0 / epoch) * F.mse_loss(w2, x) - (1.0 - 1.0 / epoch) * F.mse_loss(w3, x)
                losses.append(float((loss1 + loss2).detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = USADWindowDataset(data, window_size=self.window_size, stride=self.stride)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size:
            raise ValueError("series is shorter than usad_window_size")
        if fit:
            self.n_features_in_ = data.shape[1]
        elif data.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {data.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(data, copy=False)

    def _to_point_scores(self, window_scores: np.ndarray, starts: Iterable[int], point_count: int) -> np.ndarray:
        sums = np.zeros(point_count, dtype=np.float64)
        counts = np.zeros(point_count, dtype=np.float64)
        for start, scores in zip(starts, window_scores):
            start = int(start)
            end = start + self.window_size
            sums[start:end] += scores[: self.window_size]
            counts[start:end] += 1.0
        missing = counts == 0
        if np.any(missing):
            sums[missing] = float(np.mean(window_scores))
            counts[missing] = 1.0
        return sums / counts

    def _make_scaler(self):
        if self.scaler_type == "minmax":
            return MinMaxScaler()
        if self.scaler_type == "standard":
            return StandardScaler()
        raise ValueError("usad_scaler_type must be 'minmax' or 'standard'")

    def _set_seed(self) -> None:
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
