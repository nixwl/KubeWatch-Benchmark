"""Simple PyTorch sliding-window loader for ``Datasets/kube-watch``.

The loader is intentionally narrow: it returns time-series windows from either
the stack dataset or one entity dataset. Test labels are returned when present;
train labels are not expected.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "Datasets" / "kube-watch"

SUPPORTED_DATASETS = ("kube_controlplane", "kube_pod_10d", "node_30d")
SUPPORTED_SPLITS = ("train", "test")
SUPPORTED_LEVELS = ("stack", "entity")


@dataclass(frozen=True)
class Segment:
    start: int
    row_count: int


@dataclass(frozen=True)
class SegmentPlan:
    segment: Segment
    window_count: int


class KubeWatchDataset(Dataset):
    """Sliding-window dataset for kube-watch arrays."""

    def __init__(
        self,
        dataset: str,
        split: str,
        level: str = "stack",
        entity: Optional[str] = None,
        data_root: Path | str = DEFAULT_DATA_ROOT,
        window_size: int = 100,
        step: int = 1,
        return_labels: bool = True,
        dtype: torch.dtype = torch.float32,
        label_dtype: torch.dtype = torch.float32,
        mmap: bool = True,
    ) -> None:
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(f"dataset must be one of {SUPPORTED_DATASETS}, got {dataset!r}")
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"split must be one of {SUPPORTED_SPLITS}, got {split!r}")
        if level not in SUPPORTED_LEVELS:
            raise ValueError(f"level must be one of {SUPPORTED_LEVELS}, got {level!r}")
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if step <= 0:
            raise ValueError("step must be positive")

        self.dataset_name = dataset
        self.split = split
        self.level = level
        self.entity = entity
        self.data_root = self._resolve_data_root(Path(data_root))
        self.window_size = int(window_size)
        self.step = int(step)
        self.return_labels = bool(return_labels)
        self.dtype = dtype
        self.label_dtype = label_dtype
        self.mmap = bool(mmap)

        paths = self._resolve_paths()
        self.array_path = paths["array"]
        self.label_path = paths.get("label")
        self.segment_path = paths["segments"]
        self.metadata_path = paths.get("metadata")
        self.entity = paths.get("entity", self.entity)

        self.data = self._load_array(self.array_path, mmap=self.mmap)
        if self.data.ndim != 2 or self.data.shape[1] < 2:
            raise ValueError(f"expected 2-D array with time + features, got {self.data.shape}")

        self.labels = self._load_labels()
        self.feature_names = self._load_feature_names()
        self.segments = self._read_segments(self.segment_path)
        self.segment_plans = self._build_segment_plans(self.segments)
        self.cumulative_counts = self._build_cumulative_counts(self.segment_plans)

    @staticmethod
    def _resolve_data_root(path: Path) -> Path:
        path = path.resolve()
        if path.exists():
            return path

        if path.name in {"kube-watch", "kube-watch-v2"}:
            repo_candidate = REPO_ROOT / "Datasets" / path.name
            if repo_candidate.exists():
                return repo_candidate.resolve()

        if path.name in {"kube-watch", "kube-watch-v2"} and path.parent.name == "Dataset":
            plural = path.parent.parent / "Datasets" / path.name
            if plural.exists():
                return plural.resolve()
        if path.name in {"kube-watch", "kube-watch-v2"} and path.parent.name == "Datasets":
            singular = path.parent.parent / "Dataset" / path.name
            if singular.exists():
                return singular.resolve()
        raise FileNotFoundError(f"kube-watch data root not found: {path}")

    def _resolve_paths(self) -> Dict[str, Path | str]:
        dataset_root = self.data_root / self.dataset_name
        if self.level == "stack":
            prefix = self.dataset_name
            base = self._resolve_stack_base(dataset_root, prefix, self.split)
            label = base / f"{prefix}_{self.split}_labels.npy"
            return {
                "array": self._first_existing(base / f"{prefix}_{self.split}.npy", base / f"{prefix}_{self.split}.zip"),
                "label": label if label.exists() else None,
                "segments": base / f"{prefix}_{self.split}_segments.csv",
                "metadata": self._first_existing_optional(
                    base / f"{prefix}_reconstruct_metadata.json",
                    base / f"{prefix}_new_split_metadata.json",
                    dataset_root / f"{prefix}_reconstruct_metadata.json",
                    dataset_root / f"{prefix}_new_split_metadata.json",
                ),
            }

        entity_root = dataset_root / "entity"
        entity_dir = self._resolve_entity_dir(entity_root)
        return {
            "array": self._single_match(entity_dir, f"*_{self.split}.npy"),
            "label": self._optional_single_match(entity_dir, f"*_{self.split}_labels.npy"),
            "segments": self._single_match(entity_dir, f"*_{self.split}_segments.csv"),
            "metadata": self._optional_single_match(entity_dir, "*_metadata.json"),
            "entity": entity_dir.name,
        }

    @staticmethod
    def _resolve_stack_base(dataset_root: Path, prefix: str, split: str) -> Path:
        for base in (dataset_root / "stack", dataset_root):
            if (base / f"{prefix}_{split}.npy").exists() or (base / f"{prefix}_{split}.zip").exists():
                return base
        return dataset_root / "stack"

    @staticmethod
    def _first_existing(*paths: Path) -> Path:
        for path in paths:
            if path.exists():
                return path
        candidates = ", ".join(str(path) for path in paths)
        raise FileNotFoundError(f"none of these files exist: {candidates}")

    @staticmethod
    def _first_existing_optional(*paths: Path) -> Optional[Path]:
        for path in paths:
            if path.exists():
                return path
        return None

    def _resolve_entity_dir(self, entity_root: Path) -> Path:
        if not entity_root.exists():
            raise FileNotFoundError(f"entity directory not found: {entity_root}")
        if self.entity:
            entity_dir = entity_root / self.entity
            if entity_dir.exists():
                return entity_dir
            choices = ", ".join(self.list_entities(self.data_root, self.dataset_name))
            raise FileNotFoundError(f"entity {self.entity!r} not found. Available entities: {choices}")

        entity_dirs = [path for path in entity_root.iterdir() if path.is_dir()]
        if len(entity_dirs) == 1:
            return entity_dirs[0]
        choices = ", ".join(path.name for path in entity_dirs)
        raise ValueError(f"entity is required for {self.dataset_name}. Available entities: {choices}")

    @staticmethod
    def _single_match(directory: Path, pattern: str) -> Path:
        matches = sorted(directory.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one match for {directory / pattern}, got {len(matches)}")
        return matches[0]

    @staticmethod
    def _optional_single_match(directory: Path, pattern: str) -> Optional[Path]:
        matches = sorted(directory.glob(pattern))
        if not matches:
            return None
        if len(matches) != 1:
            raise FileNotFoundError(f"expected at most one match for {directory / pattern}, got {len(matches)}")
        return matches[0]

    @staticmethod
    def _load_array(path: Path, mmap: bool) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(path, mmap_mode="r" if mmap else None)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                npy_names = [name for name in archive.namelist() if name.endswith(".npy")]
                if len(npy_names) != 1:
                    raise ValueError(f"expected one .npy inside {path}, got {len(npy_names)}")
                with archive.open(npy_names[0]) as handle:
                    return np.load(io.BytesIO(handle.read()))
        raise ValueError(f"unsupported array file type: {path}")

    def _load_labels(self) -> Optional[np.ndarray]:
        if not self.return_labels:
            return None
        if self.label_path is None or not Path(self.label_path).exists():
            if self.split == "train":
                return None
            raise FileNotFoundError(f"label file not found: {self.label_path}")

        labels = np.load(self.label_path, mmap_mode="r" if self.mmap else None)
        if labels.shape[0] != self.data.shape[0]:
            raise ValueError(f"label rows do not match data rows: {labels.shape[0]} != {self.data.shape[0]}")
        expected_features = self.data.shape[1] - 1
        if labels.ndim != 2 or labels.shape[1] != expected_features:
            raise ValueError(f"label shape {labels.shape} does not match feature count {expected_features}")
        return labels

    def _load_feature_names(self) -> List[str]:
        if self.metadata_path and Path(self.metadata_path).exists():
            metadata = json.loads(Path(self.metadata_path).read_text(encoding="utf-8-sig"))
            columns = metadata.get("feature_columns")
            if isinstance(columns, list) and columns:
                return [str(column) for column in columns]
        return [f"feature_{idx}" for idx in range(self.data.shape[1] - 1)]

    @staticmethod
    def _read_segments(path: Path) -> List[Segment]:
        if not path.exists():
            raise FileNotFoundError(f"segment file not found: {path}")

        segments: List[Segment] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("segment_kind", "data") != "data":
                    continue
                segments.append(Segment(start=int(row["output_row_start"]), row_count=int(row["row_count"])))
        return segments

    def _build_segment_plans(self, segments: Sequence[Segment]) -> List[SegmentPlan]:
        plans: List[SegmentPlan] = []
        for segment in segments:
            if segment.row_count < self.window_size:
                continue
            window_count = ((segment.row_count - self.window_size) // self.step) + 1
            plans.append(SegmentPlan(segment=segment, window_count=window_count))
        return plans

    @staticmethod
    def _build_cumulative_counts(plans: Sequence[SegmentPlan]) -> List[int]:
        total = 0
        counts: List[int] = []
        for plan in plans:
            total += plan.window_count
            counts.append(total)
        return counts

    def __len__(self) -> int:
        return self.cumulative_counts[-1] if self.cumulative_counts else 0

    def _locate(self, index: int) -> int:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        plan_index = bisect_right(self.cumulative_counts, index)
        previous = 0 if plan_index == 0 else self.cumulative_counts[plan_index - 1]
        plan = self.segment_plans[plan_index]
        local_index = index - previous
        return plan.segment.start + (local_index * self.step)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        start = self._locate(index)
        end = start + self.window_size

        sample: Dict[str, torch.Tensor] = {
            "x": torch.as_tensor(np.asarray(self.data[start:end, 1:], dtype=np.float32), dtype=self.dtype)
        }
        if self.labels is not None:
            sample["label"] = torch.as_tensor(
                np.asarray(self.labels[start:end, :], dtype=np.float32),
                dtype=self.label_dtype,
            )
        return sample

    def summary(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "split": self.split,
            "level": self.level,
            "entity": self.entity,
            "array_path": str(self.array_path),
            "label_path": str(self.label_path) if self.label_path else None,
            "shape": tuple(int(value) for value in self.data.shape),
            "feature_count": int(self.data.shape[1] - 1),
            "window_size": self.window_size,
            "step": self.step,
            "segment_count": len(self.segment_plans),
            "window_count": len(self),
            "has_labels": self.labels is not None,
        }

    @staticmethod
    def list_entities(data_root: Path | str, dataset: str) -> List[str]:
        entity_root = Path(data_root) / dataset / "entity"
        if not entity_root.exists():
            return []
        return sorted(path.name for path in entity_root.iterdir() if path.is_dir())


def kube_watch_collate(samples: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("cannot collate an empty batch")

    batch = {"x": torch.stack([sample["x"] for sample in samples], dim=0)}
    if "label" in samples[0]:
        batch["label"] = torch.stack([sample["label"] for sample in samples], dim=0)
    return batch


class KubeWatchDataLoader(DataLoader):
    """DataLoader wrapper using the kube-watch collate function."""

    def __init__(
        self,
        dataset: KubeWatchDataset,
        batch_size: int = 64,
        shuffle: bool = False,
        drop_last: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if persistent_workers and num_workers == 0:
            raise ValueError("persistent_workers requires num_workers > 0")

        generator = None
        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(seed))

        super().__init__(
            dataset=dataset,
            batch_size=int(batch_size),
            shuffle=bool(shuffle),
            drop_last=bool(drop_last),
            num_workers=int(num_workers),
            pin_memory=bool(pin_memory),
            persistent_workers=bool(persistent_workers),
            collate_fn=kube_watch_collate,
            generator=generator,
        )


def get_loader(
    dataset: str,
    split: Optional[str] = None,
    level: str = "stack",
    entity: Optional[str] = None,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    window_size: int = 100,
    step: int = 1,
    batch_size: int = 64,
    shuffle_train: bool = True,
    drop_last_train: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    seed: Optional[int] = 42,
    return_labels: bool = True,
    dtype: torch.dtype = torch.float32,
    label_dtype: torch.dtype = torch.float32,
    mmap: bool = True,
) -> KubeWatchDataLoader | Dict[str, KubeWatchDataLoader]:
    """Return one loader or both train/test loaders for kube-watch."""

    splits = SUPPORTED_SPLITS if split is None else (split,)
    loaders: Dict[str, KubeWatchDataLoader] = {}
    for split_name in splits:
        dataset_obj = KubeWatchDataset(
            dataset=dataset,
            split=split_name,
            level=level,
            entity=entity,
            data_root=data_root,
            window_size=window_size,
            step=step,
            return_labels=return_labels,
            dtype=dtype,
            label_dtype=label_dtype,
            mmap=mmap,
        )
        shuffle = bool(shuffle_train and split_name == "train")
        loaders[split_name] = KubeWatchDataLoader(
            dataset=dataset_obj,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=bool(drop_last_train and split_name == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            seed=seed if shuffle else None,
        )

    if split is not None:
        return loaders[split]
    return loaders


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test kube-watch sliding-window loaders.")
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="node_30d")
    parser.add_argument("--split", choices=SUPPORTED_SPLITS, default="train")
    parser.add_argument("--level", choices=SUPPORTED_LEVELS, default="stack")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    loader = get_loader(
        dataset=args.dataset,
        split=args.split,
        level=args.level,
        entity=args.entity,
        window_size=args.window_size,
        step=args.step,
        batch_size=args.batch_size,
        shuffle_train=False,
    )
    assert isinstance(loader, KubeWatchDataLoader)
    batch = next(iter(loader))
    print(json.dumps(loader.dataset.summary(), ensure_ascii=False))
    print(
        json.dumps(
            {
                "x": list(batch["x"].shape),
                "label": list(batch["label"].shape) if "label" in batch else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
