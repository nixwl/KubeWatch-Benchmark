from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IForestDetector:
    """Isolation Forest detector with TSB-AD style anomaly score direction."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: str | int | float = "auto",
        contamination: float = 0.1,
        max_features: float | int = 1.0,
        bootstrap: bool = False,
        n_jobs: int = 1,
        random_state: int = 42,
        verbose: int = 0,
        normalize: bool = True,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.contamination = float(contamination)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.n_jobs = int(n_jobs)
        self.random_state = int(random_state)
        self.verbose = int(verbose)
        self.normalize = bool(normalize)

        self.scaler = StandardScaler() if self.normalize else None
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "IForestDetector":
        x = self._validate_series(x, fit=True)
        features = self.scaler.fit_transform(x) if self.scaler else x
        self.model.fit(features)
        self.decision_scores_ = self._feature_scores(features)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x = self._validate_series(x, fit=False)
        features = self.scaler.transform(x) if self.scaler else x
        return self._feature_scores(features)

    def _validate_series(self, x: np.ndarray, fit: bool) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2:
            raise ValueError(f"expected a 2-D time series, got shape {x.shape}")
        if fit:
            self.n_features_in_ = int(x.shape[1])
        elif x.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {x.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(x, copy=False)

    def _feature_scores(self, features: np.ndarray) -> np.ndarray:
        return -self.model.decision_function(features).reshape(-1)
