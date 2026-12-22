"""Prepare stratified Banking77 train/val/test splits as JSONL files."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from datasets import load_dataset
from sklearn.model_selection import train_test_split

VAL_SIZE = 2003
EXPECTED_TRAIN_ROWS = 10_003
EXPECTED_TEST_ROWS = 3_080
EXPECTED_NUM_LABELS = 77


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_record(
    prefix: str, orig_idx: int, text: str, label: int, label_names: list[str]
) -> dict[str, Any]:
    return {
        "id": f"b77_{prefix}_{orig_idx}",
        "text": text,
        "label": int(label),
        "label_name": label_names[int(label)],
    }


def prepare_splits(output_dir: Path, seed: int = 42) -> None:
    """Download PolyAI/banking77 and write stratified train/val/test JSONL splits.

    Splits the 10,003 original train rows into 8,000 train and 2,003 validation rows
    using a stratified split, leaving the 3,080 test rows untouched. Writes
    ``train.jsonl``, ``val.jsonl``, ``test.jsonl``, and ``labels.json`` into
    ``output_dir``.
    """
    dataset = load_dataset("PolyAI/banking77")
    train_ds = dataset["train"]
    test_ds = dataset["test"]

    label_names: list[str] = list(train_ds.features["label"].names)
    if len(label_names) != EXPECTED_NUM_LABELS:
        raise ValueError(f"Expected {EXPECTED_NUM_LABELS} labels, got {len(label_names)}")
    if len(train_ds) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_ROWS} train rows, got {len(train_ds)}")
    if len(test_ds) != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS} test rows, got {len(test_ds)}")

    all_train_indices = list(range(len(train_ds)))
    all_train_labels = [int(label) for label in train_ds["label"]]

    train_indices, val_indices = train_test_split(
        all_train_indices,
        test_size=VAL_SIZE,
        random_state=seed,
        stratify=all_train_labels,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = (
        _build_record(
            "train", idx, str(train_ds[idx]["text"]), int(train_ds[idx]["label"]), label_names
        )
        for idx in train_indices
    )
    val_records = (
        _build_record(
            "train", idx, str(train_ds[idx]["text"]), int(train_ds[idx]["label"]), label_names
        )
        for idx in val_indices
    )
    test_records = (
        _build_record(
            "test", idx, str(test_ds[idx]["text"]), int(test_ds[idx]["label"]), label_names
        )
        for idx in range(len(test_ds))
    )

    _write_jsonl(output_dir / "train.jsonl", train_records)
    _write_jsonl(output_dir / "val.jsonl", val_records)
    _write_jsonl(output_dir / "test.jsonl", test_records)
    (output_dir / "labels.json").write_text(
        json.dumps(label_names, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified Banking77 dataset splits.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory where train.jsonl, val.jsonl, test.jsonl, and labels.json are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the stratified train/val split.",
    )
    args = parser.parse_args()
    prepare_splits(output_dir=args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
