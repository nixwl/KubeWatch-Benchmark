from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class WindowDataset(Dataset):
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
        stride = max(int(stride), 1)
        starts = list(range(0, length - window_size + 1, stride))
        last = length - window_size
        if starts[-1] != last:
            starts.append(last)
        return starts


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "leakyrelu":
        return nn.LeakyReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unsupported activation: {name}")


def _hidden_dims(value: list[int] | str | int) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]


class DeepSVDDNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        window_size: int,
        network: str,
        hidden_dims: list[int],
        rep_dim: int,
        activation: str,
        bias: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = network.lower()
        self.n_features = int(n_features)
        self.window_size = int(window_size)
        self.rep_dim = int(rep_dim)

        if self.network in {"lstm", "gru"}:
            hidden_dim = hidden_dims[0] if hidden_dims else rep_dim
            num_layers = max(len(hidden_dims), 1)
            recurrent = nn.LSTM if self.network == "lstm" else nn.GRU
            self.encoder = recurrent(
                input_size=self.n_features,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bias=bias,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.projection = nn.Linear(hidden_dim, self.rep_dim, bias=bias)
        elif self.network == "mlp":
            layers: list[nn.Module] = []
            in_dim = self.window_size * self.n_features
            for hidden_dim in hidden_dims:
                layers += [nn.Linear(in_dim, hidden_dim, bias=bias), _activation(activation)]
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, self.rep_dim, bias=bias))
            self.encoder = nn.Sequential(*layers)
        else:
            raise ValueError("deep_svdd_network must be one of: lstm, gru, mlp")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.network in {"lstm", "gru"}:
            output, hidden = self.encoder(x)
            if self.network == "lstm":
                hidden = hidden[0]
            return self.projection(hidden[-1])
        return self.encoder(x.reshape(x.shape[0], -1))


class DSVDDLoss(nn.Module):
    def __init__(self, center: torch.Tensor, reduction: str = "mean") -> None:
        super().__init__()
        self.center = center
        self.reduction = reduction

    def forward(self, rep: torch.Tensor, reduction: str | None = None) -> torch.Tensor:
        loss = torch.sum((rep - self.center) ** 2, dim=1)
        reduction = reduction or self.reduction
        if reduction == "mean":
            return torch.mean(loss)
        if reduction == "sum":
            return torch.sum(loss)
        if reduction == "none":
            return loss
        raise ValueError(f"unsupported reduction: {reduction}")


class DeepSVDDDetector:
    """DeepOD-style Deep SVDD for time-series windows."""

    def __init__(
        self,
        window_size: int = 30,
        stride: int = 10,
        rep_dim: int = 64,
        hidden_dims: list[int] | str | int = "512",
        network: str = "lstm",
        activation: str = "GELU",
        bias: bool = False,
        dropout: float = 0.0,
        epochs: int = 100,
        batch_size: int = 64,
        lr: float = 1e-5,
        weight_decay: float = 0.0,
        validation_size: float = 0.2,
        patience: int = 10,
        center_eps: float = 0.1,
        normalize: bool = True,
        device: str | None = None,
        verbose: bool = True,
        random_state: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.rep_dim = int(rep_dim)
        self.hidden_dims = _hidden_dims(hidden_dims)
        self.network = str(network)
        self.activation = str(activation)
        self.bias = bool(bias)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.center_eps = float(center_eps)
        self.normalize = bool(normalize)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.random_state = int(random_state)

        self.scaler = StandardScaler() if self.normalize else None
        self.model: DeepSVDDNet | None = None
        self.center: torch.Tensor | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "DeepSVDDDetector":
        self._set_seed()
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        self.model = DeepSVDDNet(
            n_features=train_data.shape[1],
            window_size=self.window_size,
            network=self.network,
            hidden_dims=self.hidden_dims,
            rep_dim=self.rep_dim,
            activation=self.activation,
            bias=self.bias,
            dropout=self.dropout,
        ).to(self.device_name)

        split = int((1 - self.validation_size) * len(train_data))
        split = min(max(split, self.window_size), len(train_data))
        ts_train = train_data[:split]
        ts_valid = train_data[split:]
        if len(ts_valid) < self.window_size:
            ts_valid = ts_train

        train_loader = self._loader(ts_train, shuffle=True)
        valid_loader = self._loader(ts_valid, shuffle=False)
        self.center = self._set_center(train_loader)
        criterion = DSVDDLoss(self.center)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer, criterion)
            valid_loss = self._valid_epoch(valid_loader, criterion)
            if self.verbose:
                print(f"DeepSVDD Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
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
        if self.model is None or self.center is None:
            raise RuntimeError("model has not been fitted")
        data = self._validate_series(data, fit=False)
        eval_data = self.scaler.transform(data) if self.scaler else data
        dataset = WindowDataset(eval_data, window_size=self.window_size, stride=self.stride)
        if len(dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        criterion = DSVDDLoss(self.center, reduction="none")
        window_scores = []
        self.model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False):
                batch = batch.to(self.device_name)
                rep = self.model(batch.float())
                window_scores.append(criterion(rep).detach().cpu().numpy())
        scores = np.concatenate(window_scores).astype(np.float64)
        return self._to_point_scores(scores, dataset.starts, len(data))

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer, criterion: DSVDDLoss) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            batch = batch.to(self.device_name)
            optimizer.zero_grad()
            rep = self.model(batch.float())
            loss = criterion(rep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _valid_epoch(self, loader: DataLoader, criterion: DSVDDLoss) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device_name)
                rep = self.model(batch.float())
                loss = criterion(rep)
                losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _set_center(self, loader: DataLoader) -> torch.Tensor:
        self.model.eval()
        reps = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device_name)
                reps.append(self.model(batch.float()).detach())
        center = torch.mean(torch.cat(reps, dim=0), dim=0)
        center[(torch.abs(center) < self.center_eps) & (center < 0)] = -self.center_eps
        center[(torch.abs(center) < self.center_eps) & (center > 0)] = self.center_eps
        return center

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = WindowDataset(data, window_size=self.window_size, stride=self.stride)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size:
            raise ValueError("series is shorter than deep_svdd_window_size")
        if fit:
            self.n_features_in_ = data.shape[1]
        elif data.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {data.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(data, copy=False)

    def _to_point_scores(self, window_scores: np.ndarray, starts: Iterable[int], point_count: int) -> np.ndarray:
        sums = np.zeros(point_count, dtype=np.float64)
        counts = np.zeros(point_count, dtype=np.float64)
        for start, score in zip(starts, window_scores):
            end = int(start) + self.window_size
            sums[start:end] += float(score)
            counts[start:end] += 1.0
        filled = counts > 0
        if not np.all(filled):
            sums[~filled] = np.mean(window_scores)
            counts[~filled] = 1.0
        return sums / counts

    def _set_seed(self) -> None:
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
