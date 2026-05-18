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


class THOCWindowDataset(Dataset):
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


class DRNN(nn.Module):
    """Dilated RNN used by the THOC-Pytorch reference implementation."""

    def __init__(
        self,
        n_input: int,
        n_hidden: int,
        n_layers: int,
        dropout: float = 0.0,
        cell_type: str = "GRU",
        batch_first: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.dilations = [2**i for i in range(n_layers)]
        self.cell_type = cell_type.upper()
        self.batch_first = bool(batch_first)
        self.device_name = device

        if self.cell_type == "GRU":
            cell = nn.GRU
        elif self.cell_type == "RNN":
            cell = nn.RNN
        elif self.cell_type == "LSTM":
            cell = nn.LSTM
        else:
            raise ValueError(f"unsupported THOC RNN cell: {cell_type}")

        layers = []
        for i in range(n_layers):
            layers.append(cell(n_input if i == 0 else n_hidden, n_hidden, dropout=dropout))
        self.cells = nn.ModuleList(layers)

    def forward(self, inputs: torch.Tensor, hidden=None) -> list[torch.Tensor]:
        inputs = inputs.transpose(0, 1) if self.batch_first else inputs
        outputs = []
        for i, (cell, dilation) in enumerate(zip(self.cells, self.dilations)):
            if hidden is None:
                inputs, _ = self.drnn_layer(cell, inputs, dilation)
            else:
                inputs, hidden[i] = self.drnn_layer(cell, inputs, dilation, hidden[i])
            outputs.append(inputs.transpose(0, 1) if self.batch_first else inputs)
        return outputs

    def drnn_layer(self, cell: nn.Module, inputs: torch.Tensor, rate: int, hidden=None):
        n_steps = len(inputs)
        batch_size = inputs[0].size(0)
        hidden_size = cell.hidden_size
        inputs, _ = self._pad_inputs(inputs, n_steps, rate)
        dilated_inputs = self._prepare_inputs(inputs, rate)
        if hidden is None:
            dilated_outputs, hidden = self._apply_cell(dilated_inputs, cell, batch_size, rate, hidden_size)
        else:
            hidden = self._prepare_inputs(hidden, rate)
            dilated_outputs, hidden = self._apply_cell(
                dilated_inputs,
                cell,
                batch_size,
                rate,
                hidden_size,
                hidden=hidden,
            )
        splitted_outputs = self._split_outputs(dilated_outputs, rate)
        return self._unpad_outputs(splitted_outputs, n_steps), hidden

    def _apply_cell(
        self,
        dilated_inputs: torch.Tensor,
        cell: nn.Module,
        batch_size: int,
        rate: int,
        hidden_size: int,
        hidden=None,
    ):
        if hidden is None:
            if self.cell_type == "LSTM":
                hidden_state, memory = self.init_hidden(batch_size * rate, hidden_size)
                hidden = (hidden_state.unsqueeze(0), memory.unsqueeze(0))
            else:
                hidden = self.init_hidden(batch_size * rate, hidden_size).unsqueeze(0)
        return cell(dilated_inputs, hidden)

    @staticmethod
    def _unpad_outputs(splitted_outputs: torch.Tensor, n_steps: int) -> torch.Tensor:
        return splitted_outputs[:n_steps]

    @staticmethod
    def _split_outputs(dilated_outputs: torch.Tensor, rate: int) -> torch.Tensor:
        batch_size = dilated_outputs.size(1) // rate
        blocks = [dilated_outputs[:, i * batch_size : (i + 1) * batch_size, :] for i in range(rate)]
        interleaved = torch.stack(blocks).transpose(1, 0).contiguous()
        return interleaved.view(dilated_outputs.size(0) * rate, batch_size, dilated_outputs.size(2))

    def _pad_inputs(self, inputs: torch.Tensor, n_steps: int, rate: int):
        if n_steps % rate == 0:
            return inputs, n_steps // rate
        dilated_steps = n_steps // rate + 1
        zeros = torch.zeros(
            dilated_steps * rate - inputs.size(0),
            inputs.size(1),
            inputs.size(2),
            device=inputs.device,
        )
        return torch.cat((inputs, zeros)), dilated_steps

    @staticmethod
    def _prepare_inputs(inputs: torch.Tensor, rate: int) -> torch.Tensor:
        return torch.cat([inputs[j::rate, :, :] for j in range(rate)], dim=1)

    def init_hidden(self, batch_size: int, hidden_dim: int):
        hidden = torch.zeros(batch_size, hidden_dim, device=self.device_name)
        if self.cell_type == "LSTM":
            memory = torch.zeros(batch_size, hidden_dim, device=self.device_name)
            return hidden, memory
        return hidden


class THOCNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        window_size: int,
        hidden_dim: int,
        tau: float = 1.0,
        rnn_cell: str = "GRU",
        dropout: float = 0.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.device_name = device
        self.n_features = int(n_features)
        self.window_size = int(window_size)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = math.floor(math.log(self.window_size, 2)) + 1
        self.tau = float(tau)
        self.drnn = DRNN(
            n_input=self.n_features,
            n_hidden=self.hidden_dim,
            n_layers=self.n_layers,
            dropout=dropout,
            cell_type=rnn_cell,
            batch_first=True,
            device=device,
        )
        self.clusters = nn.ParameterList(
            [nn.Parameter(torch.empty(self.hidden_dim, k_l)) for k_l in range(self.n_layers * 2, 0, -2)]
        )
        for cluster in self.clusters:
            nn.init.xavier_uniform_(cluster)
        self.cnets = nn.ModuleList(
            [nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU()) for _ in range(self.n_layers)]
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.tss_nets = nn.ModuleList([nn.Linear(self.hidden_dim, self.n_features) for _ in range(self.n_layers)])

    def forward(self, x: torch.Tensor):
        mtf_output = self.drnn(x)

        l_thoc = torch.tensor(0.0, device=x.device)
        anomaly_scores = torch.zeros(x.shape[0], device=x.device)
        f_t_bar = mtf_output[0][:, -1, :].unsqueeze(1)
        assignment_scores = []
        reachability_scores = []
        for i, cluster in enumerate(self.clusters):
            eps = 1e-8
            f_norm = torch.norm(f_t_bar, dim=-1, keepdim=True).clamp_min(eps)
            c_norm = torch.norm(cluster, dim=0, keepdim=True).clamp_min(eps)
            cosine_similarity = torch.einsum("bph,hn->bpn", f_t_bar / f_norm, cluster / c_norm)
            assignment = F.softmax(cosine_similarity / self.tau, dim=-1)
            reachability = (
                assignment.squeeze(1)
                if not assignment_scores
                else torch.einsum("bp,bpn->bn", reachability_scores[i - 1], assignment)
            )
            assignment_scores.append(assignment)
            reachability_scores.append(reachability)

            c_vectors = self.cnets[i](f_t_bar)
            f_t_bar = torch.einsum("bnp,bph->bnh", assignment.transpose(-1, -2), c_vectors)
            if i != self.n_layers - 1:
                next_clusters = assignment.shape[-1]
                last_hidden_state = mtf_output[i + 1][:, -1, :].unsqueeze(1).repeat(1, next_clusters, 1)
                f_t_bar = self.mlp(torch.cat((f_t_bar, last_hidden_state), dim=-1))

            distance = 1 - cosine_similarity
            weight = reachability.unsqueeze(1).repeat(1, assignment.shape[1], 1)
            weighted_distance = weight * distance
            anomaly_scores += torch.mean(weighted_distance, dim=(1, 2))
            l_thoc += torch.mean(weighted_distance)
        anomaly_scores /= len(self.clusters)
        l_thoc /= len(self.clusters)

        l_orth = torch.tensor(0.0, device=x.device)
        for cluster in self.clusters:
            gram = cluster.T @ cluster
            l_orth += torch.linalg.matrix_norm(gram - torch.eye(gram.shape[0], device=x.device))
        l_orth /= len(self.clusters)

        l_tss = torch.tensor(0.0, device=x.device)
        tss_terms = 0
        for i, net in enumerate(self.tss_nets):
            dilation = 2**i
            if dilation >= x.shape[1]:
                continue
            src = mtf_output[i][:, :-dilation, :]
            tgt = x[:, dilation:, :]
            l_tss += F.mse_loss(net(src), tgt)
            tss_terms += 1
        if tss_terms:
            l_tss /= tss_terms

        return anomaly_scores, {"L_THOC": l_thoc, "L_orth": l_orth, "L_TSS": l_tss}


class THOCDetector:
    """Temporal Hierarchical One-Class Network detector."""

    def __init__(
        self,
        window_size: int = 100,
        stride: int = 1,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        l2_reg: float = 1.0,
        lambda_orth: float = 1.0,
        lambda_tss: float = 1.0,
        tau: float = 1.0,
        rnn_cell: str = "GRU",
        dropout: float = 0.0,
        epochs: int = 30,
        batch_size: int = 64,
        validation_size: float = 0.2,
        patience: int = 5,
        normalize: bool = True,
        device: str | None = None,
        verbose: bool = True,
        random_state: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.l2_reg = float(l2_reg)
        self.lambda_orth = float(lambda_orth)
        self.lambda_tss = float(lambda_tss)
        self.tau = float(tau)
        self.rnn_cell = str(rnn_cell)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.random_state = int(random_state)

        self.scaler = StandardScaler() if self.normalize else None
        self.model: THOCNet | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "THOCDetector":
        self._set_seed()
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        self.model = THOCNet(
            n_features=train_data.shape[1],
            window_size=self.window_size,
            hidden_dim=self.hidden_dim,
            tau=self.tau,
            rnn_cell=self.rnn_cell,
            dropout=self.dropout,
            device=self.device_name,
        ).to(self.device_name)

        split = int((1 - self.validation_size) * len(train_data))
        split = min(max(split, self.window_size), len(train_data))
        train_series = train_data[:split]
        valid_series = train_data[split:]
        if len(valid_series) < self.window_size:
            valid_series = train_series

        train_loader = self._loader(train_series, shuffle=True)
        valid_loader = self._loader(valid_series, shuffle=False)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.l2_reg)

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer)
            valid_loss = self._valid_epoch(valid_loader)
            if self.verbose:
                print(f"THOC Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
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
        dataset = THOCWindowDataset(eval_data, window_size=self.window_size, stride=self.stride)
        if len(dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        window_scores = []
        self.model.eval()
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False):
                batch = batch.to(self.device_name)
                scores, _ = self.model(batch.float())
                window_scores.append(scores.detach().cpu().numpy())
        window_scores = np.concatenate(window_scores).astype(np.float64)
        return self._to_point_scores(window_scores, dataset.starts, len(data))

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            batch = batch.to(self.device_name)
            optimizer.zero_grad()
            _, loss_dict = self.model(batch.float())
            loss = (
                loss_dict["L_THOC"]
                + self.lambda_orth * loss_dict["L_orth"]
                + self.lambda_tss * loss_dict["L_TSS"]
            )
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
                _, loss_dict = self.model(batch.float())
                loss = (
                    loss_dict["L_THOC"]
                    + self.lambda_orth * loss_dict["L_orth"]
                    + self.lambda_tss * loss_dict["L_TSS"]
                )
                losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = THOCWindowDataset(data, window_size=self.window_size, stride=self.stride)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size:
            raise ValueError("series is shorter than thoc_window_size")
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
