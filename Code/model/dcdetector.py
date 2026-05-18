from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class DCWindowDataset(Dataset):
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


class PatchEmbedding(nn.Module):
    def __init__(self, input_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.value = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, 512, d_model))
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        if length > self.position.shape[1]:
            raise ValueError("patch sequence is longer than supported positional embedding")
        return self.dropout(self.value(x) + self.position[:, :length])


class DCAttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("dcdetector_d_model must be divisible by dcdetector_n_heads")
        self.n_heads = int(n_heads)
        self.head_dim = int(d_model // n_heads)
        self.q_patch = nn.Linear(d_model, d_model)
        self.k_patch = nn.Linear(d_model, d_model)
        self.q_inpatch = nn.Linear(d_model, d_model)
        self.k_inpatch = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, patch_repr: torch.Tensor, inpatch_repr: torch.Tensor):
        patch_attn = self._attention(self.q_patch(patch_repr), self.k_patch(patch_repr))
        inpatch_attn = self._attention(self.q_inpatch(inpatch_repr), self.k_inpatch(inpatch_repr))
        return patch_attn, inpatch_attn

    def _attention(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        batch, length, _ = q.shape
        q = q.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        return self.dropout(torch.softmax(scores, dim=-1))


class DCDetectorNet(nn.Module):
    def __init__(
        self,
        win_size: int,
        n_features: int,
        d_model: int = 128,
        n_heads: int = 1,
        e_layers: int = 2,
        patch_sizes: list[int] | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.win_size = int(win_size)
        self.n_features = int(n_features)
        self.patch_sizes = self._valid_patch_sizes(patch_sizes or [5, 10])
        self.patch_embeddings = nn.ModuleDict(
            {str(patch_size): PatchEmbedding(patch_size, d_model, dropout) for patch_size in self.patch_sizes}
        )
        self.inpatch_embeddings = nn.ModuleDict(
            {
                str(patch_size): PatchEmbedding(self.win_size // patch_size, d_model, dropout)
                for patch_size in self.patch_sizes
            }
        )
        self.layers = nn.ModuleList([DCAttentionLayer(d_model, n_heads, dropout) for _ in range(e_layers)])

    def forward(self, x: torch.Tensor):
        x = self._instance_norm(x)
        series = []
        prior = []
        for patch_size in self.patch_sizes:
            patch_repr, inpatch_repr = self._patch_views(x, patch_size)
            for layer in self.layers:
                patch_attn, inpatch_attn = layer(patch_repr, inpatch_repr)
                series.append(self._upsample_patch_attention(patch_attn, patch_size, x.shape[0]))
                prior.append(self._upsample_inpatch_attention(inpatch_attn, patch_size, x.shape[0]))
        return series, prior

    def _valid_patch_sizes(self, patch_sizes: list[int]) -> list[int]:
        valid = [int(patch_size) for patch_size in patch_sizes if self.win_size % int(patch_size) == 0]
        if not valid:
            raise ValueError("at least one dcdetector_patch_size must divide dcdetector_window_size")
        return valid

    def _patch_views(self, x: torch.Tensor, patch_size: int):
        batch, length, channels = x.shape
        patch_num = length // patch_size
        by_channel = x.permute(0, 2, 1).reshape(batch * channels, length)
        patch_tokens = by_channel.reshape(batch * channels, patch_num, patch_size)
        inpatch_tokens = by_channel.reshape(batch * channels, patch_size, patch_num)
        patch_repr = self.patch_embeddings[str(patch_size)](patch_tokens)
        inpatch_repr = self.inpatch_embeddings[str(patch_size)](inpatch_tokens)
        return patch_repr, inpatch_repr

    def _upsample_patch_attention(self, attn: torch.Tensor, patch_size: int, batch_size: int) -> torch.Tensor:
        channels = self.n_features
        attn = attn.repeat_interleave(patch_size, dim=-2).repeat_interleave(patch_size, dim=-1)
        return attn.reshape(batch_size, channels, attn.shape[1], self.win_size, self.win_size).mean(dim=1)

    def _upsample_inpatch_attention(self, attn: torch.Tensor, patch_size: int, batch_size: int) -> torch.Tensor:
        channels = self.n_features
        repeat = self.win_size // patch_size
        attn = attn.repeat_interleave(repeat, dim=-2).repeat_interleave(repeat, dim=-1)
        return attn.reshape(batch_size, channels, attn.shape[1], self.win_size, self.win_size).mean(dim=1)

    @staticmethod
    def _instance_norm(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp_min(1e-5)
        return (x - mean) / std


class DCDetector:
    """DCdetector-style dual attention contrastive anomaly detector."""

    def __init__(
        self,
        window_size: int = 100,
        stride: int = 1,
        patch_sizes: list[int] | str | None = None,
        d_model: int = 128,
        n_heads: int = 1,
        e_layers: int = 2,
        dropout: float = 0.0,
        temperature: float = 50.0,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 0.0001,
        validation_size: float = 0.2,
        patience: int = 5,
        normalize: bool = True,
        device: str | None = None,
        verbose: bool = True,
        random_state: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.patch_sizes = self._parse_patch_sizes(patch_sizes or [5, 10])
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.e_layers = int(e_layers)
        self.dropout = float(dropout)
        self.temperature = float(temperature)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.random_state = int(random_state)

        self.scaler = StandardScaler() if self.normalize else None
        self.model: DCDetectorNet | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "DCDetector":
        self._set_seed()
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        self.model = DCDetectorNet(
            win_size=self.window_size,
            n_features=train_data.shape[1],
            d_model=self.d_model,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            patch_sizes=self.patch_sizes,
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
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer)
            valid_loss = self._valid_epoch(valid_loader)
            if self.verbose:
                print(f"DCdetector Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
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
        dataset = DCWindowDataset(eval_data, window_size=self.window_size, stride=self.stride)
        if len(dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        window_scores = []
        self.model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False):
                batch = batch.to(self.device_name)
                series, prior = self.model(batch.float())
                scores = self._window_scores(series, prior)
                window_scores.append(scores.detach().cpu().numpy())
        window_scores = np.concatenate(window_scores, axis=0).astype(np.float64)
        return self._to_point_scores(window_scores, dataset.starts, len(data))

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            batch = batch.to(self.device_name)
            optimizer.zero_grad()
            series, prior = self.model(batch.float())
            series_loss, prior_loss = self._association_losses(series, prior)
            loss = prior_loss - series_loss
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
                series, prior = self.model(batch.float())
                series_loss, prior_loss = self._association_losses(series, prior)
                losses.append(float((prior_loss - series_loss).detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _association_losses(self, series: list[torch.Tensor], prior: list[torch.Tensor]):
        series_loss = torch.tensor(0.0, device=self.device_name)
        prior_loss = torch.tensor(0.0, device=self.device_name)
        for series_item, prior_item in zip(series, prior):
            prior_norm = self._normalize_prior(prior_item)
            series_loss = series_loss + torch.mean(
                self._kl(series_item, prior_norm.detach()) + self._kl(prior_norm.detach(), series_item)
            )
            prior_loss = prior_loss + torch.mean(
                self._kl(prior_norm, series_item.detach()) + self._kl(series_item.detach(), prior_norm)
            )
        count = max(len(prior), 1)
        return series_loss / count, prior_loss / count

    def _window_scores(self, series: list[torch.Tensor], prior: list[torch.Tensor]) -> torch.Tensor:
        series_loss = None
        prior_loss = None
        for series_item, prior_item in zip(series, prior):
            prior_norm = self._normalize_prior(prior_item)
            s_loss = self._kl(series_item, prior_norm.detach()) * self.temperature
            p_loss = self._kl(prior_norm, series_item.detach()) * self.temperature
            series_loss = s_loss if series_loss is None else series_loss + s_loss
            prior_loss = p_loss if prior_loss is None else prior_loss + p_loss
        return torch.softmax(-(series_loss + prior_loss), dim=-1)

    @staticmethod
    def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
        return torch.mean(torch.sum(res, dim=-1), dim=1)

    @staticmethod
    def _normalize_prior(prior: torch.Tensor) -> torch.Tensor:
        return prior / torch.sum(prior, dim=-1, keepdim=True).clamp_min(1e-6)

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = DCWindowDataset(data, window_size=self.window_size, stride=self.stride)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size:
            raise ValueError("series is shorter than dcdetector_window_size")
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

    @staticmethod
    def _parse_patch_sizes(value: list[int] | str) -> list[int]:
        if isinstance(value, str):
            return [int(item.strip()) for item in value.split(",") if item.strip()]
        return [int(item) for item in value]

    def _set_seed(self) -> None:
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
