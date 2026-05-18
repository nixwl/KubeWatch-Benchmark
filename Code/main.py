from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from solver import Solver

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "ocsvm.json"
MODEL_CHOICES = sorted(Solver.SUPPORTED_MODELS)


class Logger:
    def __init__(self, filename: Path, stream=sys.stdout) -> None:
        self.terminal = stream
        self.filename = filename
        self.filename.parent.mkdir(parents=True, exist_ok=True)

    def write(self, message: str) -> None:
        self.terminal.write(message)
        with self.filename.open("a", encoding="utf-8") as log:
            log.write(message)

    def flush(self) -> None:
        self.terminal.flush()


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        cwd_path = (Path.cwd() / path).resolve()
        path = cwd_path if cwd_path.exists() else repo_path(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def base_defaults() -> dict[str, Any]:
    return {
        "algorithm": "ocsvm",
        "dataset": "node_30d",
        "data_path": "Datasets/kube-watch-v2",
        "level": "stack",
        "window_size": 100,
        "step": 1,
        "batch_size": 128,
        "num_workers": 0,
        "pin_memory": False,
        "anomaly_ratio": 1.5,
        "point_adjust": True,
        "model_save_path": "checkpoints",
        "result_path": "result",
        "random_state": 42,
        "ocsvm_kernel": "rbf",
        "ocsvm_nu": 0.05,
        "ocsvm_gamma": "scale",
        "ocsvm_window_size": 1,
        "ocsvm_normalize": True,
        "ocsvm_max_train_samples": 10000,
    }


def flatten_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = base_defaults()
    dataset = config.get("dataset", {})
    loader = config.get("loader", {})
    evaluation = config.get("evaluation", {})
    paths = config.get("paths", {})
    algorithm = config.get("algorithm", defaults["algorithm"])
    defaults.update(
        {
            "algorithm": algorithm,
            "dataset": dataset.get("name", defaults["dataset"]),
            "data_path": dataset.get("data_path", defaults["data_path"]),
            "level": dataset.get("level", defaults["level"]),
            "window_size": loader.get("window_size", defaults["window_size"]),
            "step": loader.get("step", defaults["step"]),
            "batch_size": loader.get("batch_size", defaults["batch_size"]),
            "num_workers": loader.get("num_workers", defaults["num_workers"]),
            "pin_memory": loader.get("pin_memory", defaults["pin_memory"]),
            "anomaly_ratio": evaluation.get("anomaly_ratio", defaults["anomaly_ratio"]),
            "point_adjust": evaluation.get("point_adjust", defaults["point_adjust"]),
            "model_save_path": paths.get("model_save_path", defaults["model_save_path"]),
            "result_path": paths.get("result_path", defaults["result_path"]),
            "random_state": config.get("random_state", defaults["random_state"]),
        }
    )
    prefix = "lstm" if algorithm == "lstm_ad" else algorithm
    for key, value in config.get("model_params", {}).items():
        defaults[f"{prefix}_{key}"] = value
    return defaults


def build_parser(defaults: dict[str, Any]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="kube-watch anomaly detection benchmark")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--mode", type=str, default="benchmark", choices=["train", "test", "benchmark"])
    parser.add_argument("--algorithm", choices=MODEL_CHOICES, default=defaults["algorithm"])
    parser.add_argument("--dataset", default=defaults["dataset"])
    parser.add_argument("--data_path", default=defaults["data_path"])
    parser.add_argument("--level", default=defaults["level"], choices=["stack", "entity"])
    parser.add_argument("--window_size", type=int, default=defaults["window_size"])
    parser.add_argument("--step", type=int, default=defaults["step"])
    parser.add_argument("--batch_size", type=int, default=defaults["batch_size"])
    parser.add_argument("--num_workers", type=int, default=defaults["num_workers"])
    parser.add_argument("--pin_memory", type=str2bool, default=defaults["pin_memory"])
    parser.add_argument("--anomaly_ratio", type=float, default=defaults["anomaly_ratio"])
    parser.add_argument("--point_adjust", type=str2bool, default=defaults["point_adjust"])
    parser.add_argument("--model_save_path", default=defaults["model_save_path"])
    parser.add_argument("--result_path", default=defaults["result_path"])
    parser.add_argument("--random_state", type=int, default=defaults["random_state"])
    parser.add_argument("--ocsvm_kernel", default=defaults["ocsvm_kernel"])
    parser.add_argument("--ocsvm_nu", type=float, default=defaults["ocsvm_nu"])
    parser.add_argument("--ocsvm_gamma", default=str(defaults["ocsvm_gamma"]))
    parser.add_argument("--ocsvm_window_size", type=int, default=defaults["ocsvm_window_size"])
    parser.add_argument("--ocsvm_normalize", type=str2bool, default=defaults["ocsvm_normalize"])
    parser.add_argument("--ocsvm_max_train_samples", type=int, default=defaults["ocsvm_max_train_samples"])
    parser.set_defaults(**defaults)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    known, _ = pre_parser.parse_known_args(argv)
    defaults = flatten_config(load_config(known.config))
    args = build_parser(defaults).parse_args(argv)
    args.model_save_path = str(repo_path(args.model_save_path))
    args.result_path = str(repo_path(args.result_path))
    return args


def print_config(config: argparse.Namespace) -> None:
    print("\n")
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    print("================ Configuration ================")
    for key, value in sorted(vars(config).items()):
        print(f"{key}: {value}")
    print("=================== Benchmark =================")


def save_result(config: argparse.Namespace, solver: Solver) -> None:
    if not solver.last_metrics:
        return
    output = Path(config.result_path) / f"{config.dataset}_{config.algorithm}_metrics.json"
    payload = {
        "algorithm": config.algorithm,
        "dataset": config.dataset,
        "data_path": config.data_path,
        "level": config.level,
        "threshold": solver.last_threshold,
        "metrics": solver.last_metrics,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics: {output}")


def main(config: argparse.Namespace):
    Path(config.model_save_path).mkdir(parents=True, exist_ok=True)
    result_dir = Path(config.result_path)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / f"{config.dataset}_{config.algorithm}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    sys.stdout = Logger(log_path, sys.stdout)
    print_config(config)
    solver = Solver(vars(config))
    if config.mode == "train":
        result = solver.train()
    elif config.mode == "test":
        result = solver.test()
    else:
        result = solver.run()
    save_result(config, solver)
    return result


if __name__ == "__main__":
    main(parse_args())
