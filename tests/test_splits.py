"""Tests for the Banking77 dataset splitter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.prepare_banking77 import prepare_splits


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.fixture(scope="module")
def splits_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("banking77_splits")
    prepare_splits(out_dir, seed=42)
    return out_dir


def test_split_counts_and_labels(splits_dir: Path) -> None:
    train = _read_jsonl(splits_dir / "train.jsonl")
    val = _read_jsonl(splits_dir / "val.jsonl")
    test = _read_jsonl(splits_dir / "test.jsonl")
    labels = json.loads((splits_dir / "labels.json").read_text(encoding="utf-8"))

    assert len(train) == 8000
    assert len(val) == 2003
    assert len(test) == 3080
    assert isinstance(labels, list)
    assert len(labels) == 77
    assert len(set(labels)) == 77


def test_zero_id_overlap(splits_dir: Path) -> None:
    train_ids = {row["id"] for row in _read_jsonl(splits_dir / "train.jsonl")}
    val_ids = {row["id"] for row in _read_jsonl(splits_dir / "val.jsonl")}
    test_ids = {row["id"] for row in _read_jsonl(splits_dir / "test.jsonl")}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_all_labels_present_in_every_split(splits_dir: Path) -> None:
    expected_labels = set(range(77))
    for split_name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        rows = _read_jsonl(splits_dir / split_name)
        seen_labels = {row["label"] for row in rows}
        assert seen_labels == expected_labels


def test_determinism(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    prepare_splits(dir_a, seed=42)
    prepare_splits(dir_b, seed=42)

    for split_name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        ids_a = [row["id"] for row in _read_jsonl(dir_a / split_name)]
        ids_b = [row["id"] for row in _read_jsonl(dir_b / split_name)]
        assert ids_a == ids_b
