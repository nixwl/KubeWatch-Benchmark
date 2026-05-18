from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


class DAGMMNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        latent_dim: int,
        n_gmm: int,
        dropout: float,
    ) -> None:
        super().__init__()
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers += [nn.Linear(prev_dim, hidden_dim), nn.Tanh()]
            prev_dim = hidden_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers += [nn.Linear(prev_dim, hidden_dim), nn.Tanh()]
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        estimation_input_dim = latent_dim + 2
        self.estimation = nn.Sequential(
            nn.Linear(estimation_input_dim, 10),
            nn.Tanh(),
            nn.Dropout(p=dropout),
            nn.Linear(10, n_gmm),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor):
        enc = self.encoder(x)
        dec = self.decoder(enc)
        rec_euclidean = torch.norm(x - dec, p=2, dim=1) / (torch.norm(x, p=2, dim=1) + 1e-12)
        rec_cosine = F.cosine_similarity(x, dec, dim=1)
        z = torch.cat([enc, rec_euclidean.unsqueeze(-1), rec_cosine.unsqueeze(-1)], dim=1)
        gamma = self.estimation(z)
        return enc, dec, z, gamma


class DAGMMDetector:
    """Deep Autoencoding Gaussian Mixture Model anomaly detector."""

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        latent_dim: int = 1,
        n_gmm: int = 4,
        dropout: float = 0.5,
        epochs: int = 50,
        batch_size: int = 1024,
        lr: float = 1e-4,
        lambda_energy: float = 0.1,
        lambda_cov_diag: float = 0.005,
        validation_size: float = 0.2,
        patience: int = 5,
        normalize: bool = True,
        device: str | None = None,
        verbose: bool = True,
        eps: float = 1e-12,
    ) -> None:
        self.hidden_dims = hidden_dims or [60, 30, 10]
        self.latent_dim = int(latent_dim)
        self.n_gmm = int(n_gmm)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.lambda_energy = float(lambda_energy)
        self.lambda_cov_diag = float(lambda_cov_diag)
        self.validation_size = float(validation_size)
        self.patience = int(patience)
        self.normalize = bool(normalize)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = bool(verbose)
        self.eps = float(eps)

        self.scaler = StandardScaler() if self.normalize else None
        self.model: DAGMMNet | None = None
        self.phi: torch.Tensor | None = None
        self.mu: torch.Tensor | None = None
        self.cov: torch.Tensor | None = None
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "DAGMMDetector":
        x = self._validate_series(x, fit=True)
        train_x = self.scaler.fit_transform(x) if self.scaler else x
        self.model = DAGMMNet(
            input_dim=train_x.shape[1],
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
            n_gmm=self.n_gmm,
            dropout=self.dropout,
        ).to(self.device_name)

        split = int((1 - self.validation_size) * len(train_x))
        split = min(max(split, 1), len(train_x))
        train_loader = self._loader(train_x[:split], shuffle=True)
        valid_loader = self._loader(train_x[split:] if split < len(train_x) else train_x[:split], shuffle=False)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        best_state = None
        best_valid_loss = float("inf")
        bad_epochs = 0
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer)
            valid_loss = self._valid_epoch(valid_loader)
            if self.verbose:
                print(f"DAGMM Epoch {epoch}/{self.epochs}: train_loss={train_loss:.6f}, valid_loss={valid_loss:.6f}")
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

        self._estimate_gmm(train_x)
        self.decision_scores_ = self.decision_function(x)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        if self.model is None or self.phi is None or self.mu is None or self.cov is None:
            raise RuntimeError("model has not been fitted")
        x = self._validate_series(x, fit=False)
        data = self.scaler.transform(x) if self.scaler else x
        energies = []
        self.model.eval()
        with torch.no_grad():
            for (batch,) in self._loader(data, shuffle=False):
                batch = batch.to(self.device_name)
                _, _, z, _ = self.model(batch)
                sample_energy, _ = self._compute_energy(z, self.phi, self.mu, self.cov, size_average=False)
                energies.append(sample_energy.detach().cpu().numpy())
        return np.concatenate(energies).astype(np.float64)

    def _train_epoch(self, loader: DataLoader, optimizer: optim.Optimizer) -> float:
        self.model.train()
        losses = []
        for (batch,) in loader:
            batch = batch.to(self.device_name)
            optimizer.zero_grad()
            _, dec, z, gamma = self.model(batch)
            loss, _, _, _ = self._loss(batch, dec, z, gamma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _valid_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        losses = []
        with torch.no_grad():
            for (batch,) in loader:
                batch = batch.to(self.device_name)
                _, dec, z, gamma = self.model(batch)
                loss, _, _, _ = self._loss(batch, dec, z, gamma)
                losses.append(float(loss.detach().cpu().item()))
        return float(np.mean(losses)) if losses else 0.0

    def _estimate_gmm(self, x: np.ndarray) -> None:
        z_chunks = []
        gamma_chunks = []
        self.model.eval()
        with torch.no_grad():
            for (batch,) in self._loader(x, shuffle=False):
                batch = batch.to(self.device_name)
                _, _, z, gamma = self.model(batch)
                z_chunks.append(z)
                gamma_chunks.append(gamma)
            z_all = torch.cat(z_chunks, dim=0)
            gamma_all = torch.cat(gamma_chunks, dim=0)
            self.phi, self.mu, self.cov = self._compute_gmm_params(z_all, gamma_all)

    def _loss(self, x: torch.Tensor, x_hat: torch.Tensor, z: torch.Tensor, gamma: torch.Tensor):
        recon_error = torch.mean((x - x_hat) ** 2)
        phi, mu, cov = self._compute_gmm_params(z, gamma)
        sample_energy, cov_diag = self._compute_energy(z, phi, mu, cov, size_average=True)
        loss = recon_error + self.lambda_energy * sample_energy + self.lambda_cov_diag * cov_diag
        return loss, sample_energy, recon_error, cov_diag

    def _compute_gmm_params(self, z: torch.Tensor, gamma: torch.Tensor):
        n = gamma.size(0)
        sum_gamma = torch.sum(gamma, dim=0) + self.eps
        phi = sum_gamma / n
        mu = torch.sum(gamma.unsqueeze(-1) * z.unsqueeze(1), dim=0) / sum_gamma.unsqueeze(-1)
        z_mu = z.unsqueeze(1) - mu.unsqueeze(0)
        z_mu_outer = z_mu.unsqueeze(-1) * z_mu.unsqueeze(-2)
        cov = torch.sum(gamma.unsqueeze(-1).unsqueeze(-1) * z_mu_outer, dim=0) / sum_gamma.unsqueeze(-1).unsqueeze(-1)
        return phi, mu, cov

    def _compute_energy(
        self,
        z: torch.Tensor,
        phi: torch.Tensor,
        mu: torch.Tensor,
        cov: torch.Tensor,
        size_average: bool,
    ):
        k, dim, _ = cov.size()
        z_mu = z.unsqueeze(1) - mu.unsqueeze(0)
        eye = torch.eye(dim, device=z.device).unsqueeze(0)
        cov = cov + eye * self.eps
        cov_inverse = torch.linalg.inv(cov)
        det_cov = torch.linalg.det(2 * np.pi * cov).clamp_min(self.eps)
        exp_term_tmp = -0.5 * torch.sum(torch.sum(z_mu.unsqueeze(-1) * cov_inverse.unsqueeze(0), dim=-2) * z_mu, dim=-1)
        max_val = torch.max(exp_term_tmp.clamp(min=0), dim=1, keepdim=True)[0]
        exp_term = torch.exp(exp_term_tmp - max_val)
        energy = -max_val.squeeze(-1) - torch.log(
            torch.sum(phi.unsqueeze(0) * exp_term / torch.sqrt(det_cov).unsqueeze(0), dim=1) + self.eps
        )
        if size_average:
            energy = torch.mean(energy)
        cov_diag = torch.sum(1.0 / torch.diagonal(cov, dim1=1, dim2=2))
        return energy, cov_diag

    def _loader(self, data: np.ndarray, shuffle: bool) -> DataLoader:
        tensor = torch.as_tensor(np.asarray(data, dtype=np.float32))
        return DataLoader(TensorDataset(tensor), batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _validate_series(self, x: np.ndarray, fit: bool) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2:
            raise ValueError(f"expected a 2-D time series, got shape {x.shape}")
        if fit:
            self.n_features_in_ = int(x.shape[1])
        elif x.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {x.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(x, copy=False)
