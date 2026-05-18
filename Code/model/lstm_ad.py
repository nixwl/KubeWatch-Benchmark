from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class ForecastDataset(Dataset):
    def __init__(self, data: np.ndarray, window_size: int, pred_len: int) -> None:
        self.data = torch.as_tensor(np.asarray(data, dtype=np.float32))
        self.window_size = int(window_size)
        self.pred_len = int(pred_len)

    def __len__(self) -> int:
        return max(len(self.data) - self.window_size - self.pred_len + 1, 0)

    def __getitem__(self, index: int):
        x_start = index
        x_end = x_start + self.window_size
        y_end = x_end + self.pred_len
        return self.data[x_start:x_end], self.data[x_end:y_end]


class LSTMForecastModel(nn.Module):
    def __init__(self, feats: int, hidden_dim: int, pred_len: int, num_layers: int) -> None:
        super().__init__()
        self.feats = int(feats)
        self.pred_len = int(pred_len)
        self.encoder = nn.LSTM(
            input_size=self.feats,
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=self.feats,
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
        )
        self.activation = nn.GELU()
        self.fc = nn.Linear(int(hidden_dim), self.feats)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        _, hidden = self.encoder(src)
        decoder_input = torch.zeros(src.shape[0], 1, self.feats, device=src.device)
        outputs = []
        for _ in range(self.pred_len):
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            decoder_output = self.activation(decoder_output)
            decoder_input = self.fc(decoder_output)
            outputs.append(decoder_input)
        return torch.cat(outputs, dim=1)


class LSTMADDetector:
    """TSB-AD style LSTMAD forecaster scored by prediction MSE."""

    def __init__(
        self,
        window_size: int = 100,
        pred_len: int = 1,
        batch_size: int = 128,
        epochs: int = 50,
        lr: float = 0.0008,
        hidden_dim: int = 20,
        num_layers: int = 2,
        validation_size: float = 0.2,
        patience: int = 3,
        normalize: bool = True,
        device: str | None = None,
        verbose: bool = True,
    ) -> None:
        self.window_size = int(window_size)
        self.pred_len = int(pred_len)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)

        self.scaler = StandardScaler() if self.normalize else None
        self.model: LSTMForecastModel | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "LSTMADDetector":
        data = self._validate_series(data, fit=True)
        train_data = self.scaler.fit_transform(data) if self.scaler else data
        self.model = LSTMForecastModel(
            feats=train_data.shape[1],
            hidden_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_layers=self.num_layers,
        ).to(self.device_name)

        split = int((1 - self.validation_size) * len(train_data))
        split = min(max(split, self.window_size + self.pred_len), len(train_data))
        ts_train = train_data[:split]
        ts_valid = train_data[split:]
        if len(ts_valid) < self.window_size + self.pred_len:
            ts_valid = ts_train

        train_loader = self._loader(ts_train, shuffle=True)
        valid_loader = self._loader(ts_valid, shuffle=False)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.75)
        loss_fn = nn.MSELoss()

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer, loss_fn)
            valid_loss = self._valid_epoch(valid_loader, loss_fn)
            scheduler.step()
            if self.verbose:
                print(f"LSTMAD Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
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
        loader = self._loader(eval_data, shuffle=False)
        if len(loader.dataset) == 0:
            return np.zeros(len(data), dtype=np.float64)

        self.model.eval()
        scores = []
        with torch.no_grad():
            for x, target in loader:
                x = x.to(self.device_name)
                target = target.to(self.device_name)
                output = self.model(x)
                mse = torch.sub(output, target).pow(2)
                scores.append(mse.reshape(mse.shape[0], -1).mean(dim=1).cpu().numpy())
        scores = np.concatenate(scores).astype(np.float64)
        return self._pad_scores(scores, len(data))

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer, loss_fn: nn.Module) -> float:
        self.model.train()
        losses = []
        for x, target in loader:
            x = x.to(self.device_name)
            target = target.to(self.device_name)
            optimizer.zero_grad()
            output = self.model(x)
            loss = loss_fn(output.reshape(output.shape[0], -1), target.reshape(target.shape[0], -1))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _valid_epoch(self, loader: DataLoader, loss_fn: nn.Module) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for x, target in loader:
                x = x.to(self.device_name)
                target = target.to(self.device_name)
                output = self.model(x)
                loss = loss_fn(output.reshape(output.shape[0], -1), target.reshape(target.shape[0], -1))
                losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = ForecastDataset(data, window_size=self.window_size, pred_len=self.pred_len)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, data: np.ndarray, fit: bool) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2:
            raise ValueError(f"expected 2-D time series, got shape {data.shape}")
        if len(data) < self.window_size + self.pred_len:
            raise ValueError("series is shorter than window_size + pred_len")
        if fit:
            self.n_features_in_ = data.shape[1]
        elif data.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {data.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(data, copy=False)

    def _pad_scores(self, scores: np.ndarray, point_count: int) -> np.ndarray:
        prefix = self.window_size + self.pred_len - 1
        if len(scores) >= point_count:
            return scores[:point_count]
        padded = np.zeros(point_count, dtype=np.float64)
        padded[:prefix] = scores[0]
        padded[prefix:] = scores[: point_count - prefix]
        return padded
