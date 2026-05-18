from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


class LOFDetector:
    """Local Outlier Factor detector with optional subsequence windows."""

    def __init__(
        self,
        n_neighbors: int = 30,
        metric: str = "minkowski",
        window_size: int = 1,
        contamination: float = 0.1,
        normalize: bool = True,
        novelty: bool = True,
        n_jobs: int = 1,
        max_train_samples: int | None = None,
        random_state: int = 42,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.window_size = int(window_size)
        self.contamination = float(contamination)
        self.normalize = bool(normalize)
        self.novelty = bool(novelty)
        self.n_jobs = int(n_jobs)
        self.max_train_samples = max_train_samples
        self.random_state = int(random_state)

        self.scaler = StandardScaler() if self.normalize else None
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            contamination=self.contamination,
            novelty=self.novelty,
            n_jobs=self.n_jobs,
        )
        self.n_features_in_: int | None = None
        self.decision_scores_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "LOFDetector":
        x = self._validate_series(x, fit=True)
        features = self._to_feature_matrix(x)
        features = self.scaler.fit_transform(features) if self.scaler else features
        fit_features = self._sample_train(features)
        self.model.fit(fit_features)
        feature_scores = self._feature_scores(features)
        self.decision_scores_ = self._to_point_scores(feature_scores, len(x))
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x = self._validate_series(x, fit=False)
        features = self._to_feature_matrix(x)
        features = self.scaler.transform(features) if self.scaler else features
        feature_scores = self._feature_scores(features)
        return self._to_point_scores(feature_scores, len(x))

    def _validate_series(self, x: np.ndarray, fit: bool) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2:
            raise ValueError(f"expected a 2-D time series, got shape {x.shape}")
        if len(x) < self.window_size:
            raise ValueError("series is shorter than window_size")
        if fit:
            self.n_features_in_ = int(x.shape[1])
        elif x.shape[1] != self.n_features_in_:
            raise ValueError(f"feature count changed: {x.shape[1]} != {self.n_features_in_}")
        return np.nan_to_num(x, copy=False)

    def _to_feature_matrix(self, x: np.ndarray) -> np.ndarray:
        if self.window_size == 1:
            return x
        windows = np.lib.stride_tricks.sliding_window_view(x, self.window_size, axis=0)
        return windows.reshape(windows.shape[0], -1)

    def _sample_train(self, features: np.ndarray) -> np.ndarray:
        if self.max_train_samples is None or len(features) <= self.max_train_samples:
            return features
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(features), size=int(self.max_train_samples), replace=False)
        indices.sort()
        return features[indices]

    def _feature_scores(self, features: np.ndarray) -> np.ndarray:
        if self.novelty:
            return -self.model.score_samples(features).reshape(-1)
        return -self.model.negative_outlier_factor_.reshape(-1)

    def _to_point_scores(self, feature_scores: np.ndarray, point_count: int) -> np.ndarray:
        if self.window_size == 1:
            return np.asarray(feature_scores, dtype=np.float64)

        sums = np.zeros(point_count, dtype=np.float64)
        counts = np.zeros(point_count, dtype=np.float64)
        for start, score in enumerate(feature_scores):
            end = start + self.window_size
            sums[start:end] += score
            counts[start:end] += 1.0
        return sums / np.maximum(counts, 1.0)
