from __future__ import annotations

import math
import random
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class ATWindowDataset(Dataset):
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


def association_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def normalize_prior(prior: torch.Tensor) -> torch.Tensor:
    return prior / torch.sum(prior, dim=-1, keepdim=True).clamp_min(1e-6)


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int) -> None:
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(self.token_conv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class AnomalyAttention(nn.Module):
    def __init__(
        self,
        win_size: int,
        mask_flag: bool = False,
        scale: float | None = None,
        attention_dropout: float = 0.0,
        output_attention: bool = True,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.mask_flag = bool(mask_flag)
        self.output_attention = bool(output_attention)
        self.dropout = nn.Dropout(attention_dropout)
        distances = torch.zeros((win_size, win_size), dtype=torch.float32)
        for i in range(win_size):
            for j in range(win_size):
                distances[i, j] = abs(i - j)
        self.register_buffer("distances", distances)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, sigma: torch.Tensor):
        batch_size, length, n_heads, head_dim = queries.shape
        scale = self.scale or 1.0 / math.sqrt(head_dim)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=queries.device), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -np.inf)
        series = self.dropout(torch.softmax(scale * scores, dim=-1))

        sigma = sigma.transpose(1, 2)
        sigma = torch.sigmoid(sigma * 5.0) + 1e-5
        sigma = torch.pow(3.0, sigma) - 1.0
        sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, length)
        prior = self.distances[:length, :length].unsqueeze(0).unsqueeze(0).repeat(batch_size, n_heads, 1, 1)
        prior = 1.0 / (math.sqrt(2 * math.pi) * sigma) * torch.exp(-(prior**2) / (2 * sigma**2))

        output = torch.einsum("bhls,bshd->blhd", series, values)
        if self.output_attention:
            return output.contiguous(), series, prior, sigma
        return output.contiguous(), None, None, None


class AttentionLayer(nn.Module):
    def __init__(self, attention: AnomalyAttention, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("anomaly_transformer_d_model must be divisible by anomaly_transformer_n_heads")
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.sigma_projection = nn.Linear(d_model, n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = int(n_heads)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        batch_size, length, _ = queries.shape
        _, source_len, _ = keys.shape
        queries = self.query_projection(queries).view(batch_size, length, self.n_heads, -1)
        keys = self.key_projection(keys).view(batch_size, source_len, self.n_heads, -1)
        values = self.value_projection(values).view(batch_size, source_len, self.n_heads, -1)
        sigma = self.sigma_projection(queries.reshape(batch_size, length, -1))
        out, series, prior, sigma = self.inner_attention(queries, keys, values, sigma)
        out = out.view(batch_size, length, -1)
        return self.out_projection(out), series, prior, sigma


class EncoderLayer(nn.Module):
    def __init__(self, attention: AttentionLayer, d_model: int, d_ff: int, dropout: float, activation: str) -> None:
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor):
        new_x, series, prior, sigma = self.attention(x, x, x)
        x = x + self.dropout(new_x)
        y = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), series, prior, sigma


class Encoder(nn.Module):
    def __init__(self, layers: list[EncoderLayer], norm_layer: nn.Module | None = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x: torch.Tensor):
        series_list = []
        prior_list = []
        sigma_list = []
        for layer in self.layers:
            x, series, prior, sigma = layer(x)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)
        if self.norm is not None:
            x = self.norm(x)
        return x, series_list, prior_list, sigma_list


class AnomalyTransformerNet(nn.Module):
    def __init__(
        self,
        win_size: int,
        enc_in: int,
        c_out: int,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.0,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.embedding = DataEmbedding(enc_in, d_model, dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        AnomalyAttention(win_size, False, attention_dropout=dropout, output_attention=True),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x: torch.Tensor):
        enc_out = self.embedding(x)
        enc_out, series, prior, sigmas = self.encoder(enc_out)
        return self.projection(enc_out), series, prior, sigmas


class AnomalyTransformerDetector:
    """Anomaly Transformer detector with association discrepancy scoring."""

    def __init__(
        self,
        window_size: int = 100,
        stride: int = 1,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.0,
        activation: str = "gelu",
        k: float = 3.0,
        temperature: float = 50.0,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 0.0001,
        weight_decay: float = 1e-5,
        validation_size: float = 0.2,
        patience: int = 3,
        normalize: bool = True,
        device: str | None = None,
        verbose: bool = True,
        random_state: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.e_layers = int(e_layers)
        self.d_ff = int(d_ff)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.k = float(k)
        self.temperature = float(temperature)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.random_state = int(random_state)

        self.scaler = StandardScaler() if self.normalize else None
        self.model: AnomalyTransformerNet | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "AnomalyTransformerDetector":
        self._set_seed()
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        self.model = AnomalyTransformerNet(
            win_size=self.window_size,
            enc_in=train_data.shape[1],
            c_out=train_data.shape[1],
            d_model=self.d_model,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            activation=self.activation,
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
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer)
            valid_loss = self._valid_epoch(valid_loader)
            scheduler.step()
            if self.verbose:
                print(
                    f"AnomalyTransformer Epoch {epoch}/{self.epochs}: "
                    f"train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}"
                )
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
        dataset = ATWindowDataset(eval_data, window_size=self.window_size, stride=self.stride)
        if len(dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        window_scores = []
        self.model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False):
                batch = batch.to(self.device_name)
                output, series, prior, _ = self.model(batch.float())
                scores = self._window_scores(batch, output, series, prior)
                window_scores.append(scores.detach().cpu().numpy())
        window_scores = np.concatenate(window_scores, axis=0).astype(np.float64)
        return self._to_point_scores(window_scores, dataset.starts, len(data))

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            batch = batch.to(self.device_name)
            optimizer.zero_grad()
            output, series, prior, _ = self.model(batch.float())
            rec_loss = F.mse_loss(output, batch)
            series_loss, prior_loss = self._association_losses(series, prior)
            loss1 = rec_loss - self.k * series_loss
            loss2 = rec_loss + self.k * prior_loss
            losses.append(float(loss1.detach().cpu().item()))
            loss1.backward(retain_graph=True)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
        return float(np.mean(losses)) if losses else 0.0

    def _valid_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device_name)
                output, series, prior, _ = self.model(batch.float())
                rec_loss = F.mse_loss(output, batch)
                series_loss, _ = self._association_losses(series, prior)
                losses.append(float((rec_loss - self.k * series_loss).detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _association_losses(self, series: list[torch.Tensor], prior: list[torch.Tensor]):
        series_loss = torch.tensor(0.0, device=self.device_name)
        prior_loss = torch.tensor(0.0, device=self.device_name)
        for series_item, prior_item in zip(series, prior):
            prior_norm = normalize_prior(prior_item)
            series_loss = series_loss + torch.mean(
                association_kl(series_item, prior_norm.detach()) + association_kl(prior_norm.detach(), series_item)
            )
            prior_loss = prior_loss + torch.mean(
                association_kl(prior_norm, series_item.detach()) + association_kl(series_item.detach(), prior_norm)
            )
        series_loss = series_loss / max(len(prior), 1)
        prior_loss = prior_loss / max(len(prior), 1)
        return series_loss, prior_loss

    def _window_scores(
        self,
        x: torch.Tensor,
        output: torch.Tensor,
        series: list[torch.Tensor],
        prior: list[torch.Tensor],
    ) -> torch.Tensor:
        rec = F.mse_loss(output, x, reduction="none").mean(dim=-1)
        series_loss = None
        prior_loss = None
        for series_item, prior_item in zip(series, prior):
            prior_norm = normalize_prior(prior_item)
            s_loss = association_kl(series_item, prior_norm.detach()) * self.temperature
            p_loss = association_kl(prior_norm, series_item.detach()) * self.temperature
            series_loss = s_loss if series_loss is None else series_loss + s_loss
            prior_loss = p_loss if prior_loss is None else prior_loss + p_loss
        if series_loss is None or prior_loss is None:
            return rec
        metric = torch.softmax(-(series_loss + prior_loss), dim=-1)
        return metric * rec

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = ATWindowDataset(data, window_size=self.window_size, stride=self.stride)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size:
            raise ValueError("series is shorter than anomaly_transformer_window_size")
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

    def _set_seed(self) -> None:
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
