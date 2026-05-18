from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from data_factory import kube_watch
from model import (
    AnomalyTransformerDetector,
    DAGMMDetector,
    DCDetector,
    DeepSVDDDetector,
    IForestDetector,
    LOFDetector,
    LSTMADDetector,
    OCSVMDetector,
    OmniAnomalyDetector,
    THOCDetector,
    USADDetector,
)

MODEL_SPECS = {
    "ocsvm": (OCSVMDetector, [("kernel", "ocsvm_kernel"), ("nu", "ocsvm_nu"), ("gamma", "ocsvm_gamma"), ("window_size", "ocsvm_window_size"), ("normalize", "ocsvm_normalize"), ("max_train_samples", "ocsvm_max_train_samples"), ("random_state", "random_state")]),
    "iforest": (IForestDetector, [("n_estimators", "iforest_n_estimators"), ("max_samples", "iforest_max_samples"), ("contamination", "iforest_contamination"), ("max_features", "iforest_max_features"), ("bootstrap", "iforest_bootstrap"), ("n_jobs", "iforest_n_jobs"), ("random_state", "random_state"), ("verbose", "iforest_verbose"), ("normalize", "iforest_normalize")]),
    "lof": (LOFDetector, [("n_neighbors", "lof_n_neighbors"), ("metric", "lof_metric"), ("window_size", "lof_window_size"), ("contamination", "lof_contamination"), ("normalize", "lof_normalize"), ("novelty", "lof_novelty"), ("n_jobs", "lof_n_jobs"), ("max_train_samples", "lof_max_train_samples"), ("random_state", "random_state")]),
    "dagmm": (DAGMMDetector, [("hidden_dims", "dagmm_hidden_dims"), ("latent_dim", "dagmm_latent_dim"), ("n_gmm", "dagmm_n_gmm"), ("dropout", "dagmm_dropout"), ("epochs", "dagmm_epochs"), ("batch_size", "dagmm_batch_size"), ("lr", "dagmm_lr"), ("lambda_energy", "dagmm_lambda_energy"), ("lambda_cov_diag", "dagmm_lambda_cov_diag"), ("validation_size", "dagmm_validation_size"), ("patience", "dagmm_patience"), ("normalize", "dagmm_normalize"), ("device", "dagmm_device"), ("verbose", "dagmm_verbose")]),
    "deep_svdd": (DeepSVDDDetector, [("window_size", "deep_svdd_window_size"), ("stride", "deep_svdd_stride"), ("rep_dim", "deep_svdd_rep_dim"), ("hidden_dims", "deep_svdd_hidden_dims"), ("network", "deep_svdd_network"), ("activation", "deep_svdd_activation"), ("bias", "deep_svdd_bias"), ("dropout", "deep_svdd_dropout"), ("epochs", "deep_svdd_epochs"), ("batch_size", "deep_svdd_batch_size"), ("lr", "deep_svdd_lr"), ("weight_decay", "deep_svdd_weight_decay"), ("validation_size", "deep_svdd_validation_size"), ("patience", "deep_svdd_patience"), ("center_eps", "deep_svdd_center_eps"), ("normalize", "deep_svdd_normalize"), ("device", "deep_svdd_device"), ("verbose", "deep_svdd_verbose"), ("random_state", "random_state")]),
    "thoc": (THOCDetector, [("window_size", "thoc_window_size"), ("stride", "thoc_stride"), ("hidden_dim", "thoc_hidden_dim"), ("lr", "thoc_lr"), ("l2_reg", "thoc_l2_reg"), ("lambda_orth", "thoc_lambda_orth"), ("lambda_tss", "thoc_lambda_tss"), ("tau", "thoc_tau"), ("rnn_cell", "thoc_rnn_cell"), ("dropout", "thoc_dropout"), ("epochs", "thoc_epochs"), ("batch_size", "thoc_batch_size"), ("validation_size", "thoc_validation_size"), ("patience", "thoc_patience"), ("normalize", "thoc_normalize"), ("device", "thoc_device"), ("verbose", "thoc_verbose"), ("random_state", "random_state")]),
    "lstm_ad": (LSTMADDetector, [("window_size", "lstm_window_size"), ("pred_len", "lstm_pred_len"), ("batch_size", "lstm_batch_size"), ("epochs", "lstm_epochs"), ("lr", "lstm_lr"), ("hidden_dim", "lstm_hidden_dim"), ("num_layers", "lstm_num_layers"), ("validation_size", "lstm_validation_size"), ("patience", "lstm_patience"), ("normalize", "lstm_normalize"), ("device", "lstm_device"), ("verbose", "lstm_verbose")]),
    "anomaly_transformer": (AnomalyTransformerDetector, [("window_size", "anomaly_transformer_window_size"), ("stride", "anomaly_transformer_stride"), ("d_model", "anomaly_transformer_d_model"), ("n_heads", "anomaly_transformer_n_heads"), ("e_layers", "anomaly_transformer_e_layers"), ("d_ff", "anomaly_transformer_d_ff"), ("dropout", "anomaly_transformer_dropout"), ("activation", "anomaly_transformer_activation"), ("k", "anomaly_transformer_k"), ("temperature", "anomaly_transformer_temperature"), ("epochs", "anomaly_transformer_epochs"), ("batch_size", "anomaly_transformer_batch_size"), ("lr", "anomaly_transformer_lr"), ("weight_decay", "anomaly_transformer_weight_decay"), ("validation_size", "anomaly_transformer_validation_size"), ("patience", "anomaly_transformer_patience"), ("normalize", "anomaly_transformer_normalize"), ("device", "anomaly_transformer_device"), ("verbose", "anomaly_transformer_verbose"), ("random_state", "random_state")]),
    "dcdetector": (DCDetector, [("window_size", "dcdetector_window_size"), ("stride", "dcdetector_stride"), ("patch_sizes", "dcdetector_patch_sizes"), ("d_model", "dcdetector_d_model"), ("n_heads", "dcdetector_n_heads"), ("e_layers", "dcdetector_e_layers"), ("dropout", "dcdetector_dropout"), ("temperature", "dcdetector_temperature"), ("epochs", "dcdetector_epochs"), ("batch_size", "dcdetector_batch_size"), ("lr", "dcdetector_lr"), ("validation_size", "dcdetector_validation_size"), ("patience", "dcdetector_patience"), ("normalize", "dcdetector_normalize"), ("device", "dcdetector_device"), ("verbose", "dcdetector_verbose"), ("random_state", "random_state")]),
    "omnianomaly": (OmniAnomalyDetector, [("window_size", "omnianomaly_window_size"), ("stride", "omnianomaly_stride"), ("hidden_dim", "omnianomaly_hidden_dim"), ("latent_dim", "omnianomaly_latent_dim"), ("num_layers", "omnianomaly_num_layers"), ("dropout", "omnianomaly_dropout"), ("beta", "omnianomaly_beta"), ("epochs", "omnianomaly_epochs"), ("batch_size", "omnianomaly_batch_size"), ("lr", "omnianomaly_lr"), ("weight_decay", "omnianomaly_weight_decay"), ("validation_size", "omnianomaly_validation_size"), ("patience", "omnianomaly_patience"), ("normalize", "omnianomaly_normalize"), ("scaler_type", "omnianomaly_scaler_type"), ("device", "omnianomaly_device"), ("verbose", "omnianomaly_verbose"), ("random_state", "random_state")]),
    "usad": (USADDetector, [("window_size", "usad_window_size"), ("stride", "usad_stride"), ("latent_dim", "usad_latent_dim"), ("hidden_ratio", "usad_hidden_ratio"), ("alpha", "usad_alpha"), ("beta", "usad_beta"), ("epochs", "usad_epochs"), ("batch_size", "usad_batch_size"), ("lr", "usad_lr"), ("validation_size", "usad_validation_size"), ("patience", "usad_patience"), ("normalize", "usad_normalize"), ("scaler_type", "usad_scaler_type"), ("device", "usad_device"), ("verbose", "usad_verbose"), ("random_state", "random_state")]),
}


class Solver:
    SUPPORTED_MODELS = set(MODEL_SPECS)

    def __init__(self, config: Dict[str, Any]) -> None:
        self.__dict__.update(config)
        self.model_name = str(getattr(self, "algorithm", "ocsvm")).lower()
        if self.model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"unsupported model: {self.model_name}. Choose one of {sorted(self.SUPPORTED_MODELS)}")
        self.model_save_path = str(self.model_save_path)
        self._loaders: Dict[str, Any] | None = None
        self.model_obj: Any | None = None
        self.last_metrics: Dict[str, Dict[str, float]] = {}
        self.last_threshold: float | None = None

    def train(self) -> Any:
        train_x, _ = self._series_from_loader(self._get_loaders()["train"], require_labels=False)
        self.model_obj = self._build_model()
        start = time.time()
        self.model_obj.fit(train_x)
        with self._checkpoint_path(".pkl").open("wb") as handle:
            pickle.dump(self.model_obj, handle)
        print(f"[{self.model_name}] trained on {train_x.shape} in {time.time() - start:.3f}s")
        return self.model_obj

    def test(self) -> Tuple[float, float, float, float]:
        if self.model_obj is None:
            checkpoint = self._checkpoint_path(".pkl")
            if checkpoint.exists():
                with checkpoint.open("rb") as handle:
                    self.model_obj = pickle.load(handle)
            else:
                self.train()

        train_x, _ = self._series_from_loader(self._get_loaders()["train"], require_labels=False)
        test_x, gt = self._series_from_loader(self._get_loaders()["test"], require_labels=True)
        train_scores = self.model_obj.decision_function(train_x)
        test_scores = self.model_obj.decision_function(test_x)
        return self._evaluate(train_scores, test_scores, gt)

    def run(self) -> Tuple[float, float, float, float]:
        self.train()
        return self.test()

    def _build_model(self) -> Any:
        cls, params = MODEL_SPECS[self.model_name]
        kwargs = {arg_name: getattr(self, attr_name) for arg_name, attr_name in params if hasattr(self, attr_name)}
        return cls(**kwargs)

    def _get_loaders(self) -> Dict[str, Any]:
        if self._loaders is not None:
            return self._loaders
        if not self._is_kube_dataset():
            raise ValueError("publish branch only includes kube-watch data loading")
        self._loaders = self._build_kube_loaders()
        return self._loaders

    def _is_kube_dataset(self) -> bool:
        return str(self.dataset).startswith("kube_") or self.dataset == "node_30d"

    def _build_kube_loaders(self) -> Dict[str, Any]:
        data_root = self._resolve_path(self.data_path or "Datasets/kube-watch-v2")
        common = {
            "dataset": self.dataset,
            "level": getattr(self, "level", "stack"),
            "entity": getattr(self, "entity", None),
            "data_root": data_root,
            "window_size": self.window_size,
            "step": self.step,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "return_labels": True,
        }
        return {
            "train": kube_watch.get_loader(split="train", shuffle_train=True, **common),
            "val": kube_watch.get_loader(split="train", shuffle_train=False, **common),
            "test": kube_watch.get_loader(split="test", shuffle_train=False, **common),
            "thre": kube_watch.get_loader(split="test", shuffle_train=False, **common),
        }

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        path = Path(path)
        if path.is_absolute():
            return path
        root = Path(__file__).resolve().parents[1]
        return (root / path).resolve()

    def _checkpoint_path(self, suffix: str) -> Path:
        save_dir = self._resolve_path(self.model_save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir / f"{self.model_name}_{self.dataset}{suffix}"

    def _series_from_loader(self, loader: Any, require_labels: bool) -> Tuple[np.ndarray, np.ndarray | None]:
        dataset = loader.dataset
        if not hasattr(dataset, "data"):
            raise ValueError(f"cannot extract raw series from {type(dataset).__name__}")
        x = np.asarray(dataset.data[:, 1:], dtype=np.float32)
        labels = getattr(dataset, "labels", None)
        return x, self._point_labels(labels, require_labels)

    @staticmethod
    def _point_labels(labels: Any, require_labels: bool) -> np.ndarray | None:
        if labels is None:
            if require_labels:
                raise ValueError("test labels are required for evaluation")
            return None
        labels = np.asarray(labels)
        if labels.ndim == 0:
            labels = labels.reshape(1)
        if labels.ndim > 1:
            labels = np.max(labels, axis=tuple(range(1, labels.ndim)))
        return (labels > 0).astype(int).reshape(-1)

    def _evaluate(self, train_scores: np.ndarray, test_scores: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, float]:
        train_scores = np.asarray(train_scores, dtype=np.float64).reshape(-1)
        test_scores = np.asarray(test_scores, dtype=np.float64).reshape(-1)
        gt = np.asarray(gt, dtype=int).reshape(-1)
        if len(test_scores) != len(gt):
            length = min(len(test_scores), len(gt))
            test_scores = test_scores[:length]
            gt = gt[:length]

        self.last_threshold = float(np.percentile(train_scores, 100 - self.anomaly_ratio))
        pred = (test_scores > self.last_threshold).astype(int)
        print(f"Threshold : {self.last_threshold:.6f}")
        raw_metrics = self._print_metric_block(pred, gt, title="Raw Evaluation", line_prefix="")
        self.last_metrics = {"raw": self._metric_dict(raw_metrics)}
        if self.point_adjust:
            adjusted_pred = self._point_adjust(pred.copy(), gt)
            pa_metrics = self._print_metric_block(adjusted_pred, gt, title="Point-Adjusted Evaluation", line_prefix="Point-adjust ")
            self.last_metrics["point_adjust"] = self._metric_dict(pa_metrics)
        return raw_metrics

    @staticmethod
    def _metric_dict(metrics: Tuple[float, float, float, float]) -> Dict[str, float]:
        accuracy, precision, recall, f_score = metrics
        return {"accuracy": float(accuracy), "precision": float(precision), "recall": float(recall), "f1": float(f_score)}

    @staticmethod
    def _print_metric_block(pred: np.ndarray, gt: np.ndarray, title: str, line_prefix: str) -> Tuple[float, float, float, float]:
        print(f"==================== {title} ====================")
        accuracy = accuracy_score(gt, pred)
        precision, recall, f_score, _ = precision_recall_fscore_support(gt, pred, average="binary", zero_division=0)
        print(
            "{}Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}".format(
                line_prefix, accuracy, precision, recall, f_score
            )
        )
        return float(accuracy), float(precision), float(recall), float(f_score)

    @staticmethod
    def _point_adjust(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        anomaly_state = False
        for i in range(len(gt)):
            if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
                anomaly_state = True
                for j in range(i, -1, -1):
                    if gt[j] == 0:
                        break
                    pred[j] = 1
                for j in range(i, len(gt)):
                    if gt[j] == 0:
                        break
                    pred[j] = 1
            elif gt[i] == 0:
                anomaly_state = False
            if anomaly_state:
                pred[i] = 1
        return pred

