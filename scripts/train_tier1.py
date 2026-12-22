"""Download the Tier-1 ONNX encoder, train a linear head on Banking77, and save artifacts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from tokenizers import CompiledTokenizer, Padding, Tokenizer, Truncation

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_ONNX_FILENAME = "onnx/model.onnx"
TOKENIZER_FILENAME = "tokenizer.json"


def _download_artifact(repo_id: str, filename: str, encoder_dir: Path) -> Path:
    """Return local path to a Hugging Face artifact, downloading only if missing."""
    local_path = encoder_dir / filename
    if local_path.is_file():
        return local_path
    encoder_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=encoder_dir,
    )
    return Path(downloaded)


def _load_split(path: Path) -> tuple[list[str], list[str], npt.NDArray[np.int64]]:
    """Load IDs, texts, and integer labels from a JSONL split file."""
    ids: list[str] = []
    texts: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.append(str(row["id"]))
            texts.append(str(row["text"]))
            labels.append(int(row["label"]))
    return ids, texts, np.asarray(labels, dtype=np.int64)


def _build_tokenizer(tokenizer_path: Path, max_length: int) -> CompiledTokenizer:
    """Load and compile a Hugging Face tokenizer with fixed-length padding/truncation."""
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.truncation = Truncation(max_length=max_length)
    tokenizer.padding = Padding(length=max_length)
    return tokenizer.compile()


def encode_texts(
    texts: Sequence[str],
    tokenizer: CompiledTokenizer,
    session: ort.InferenceSession,
    batch_size: int = 64,
) -> npt.NDArray[np.float32]:
    """Encode texts into L2-normalized float32 embeddings using attention-mask mean pooling."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    input_names = {inp.name for inp in session.get_inputs()}
    outputs_meta = session.get_outputs()
    output_names = [out.name for out in outputs_meta]
    output_name = "last_hidden_state" if "last_hidden_state" in output_names else output_names[0]

    if not texts:
        out_shape = outputs_meta[output_names.index(output_name)].shape
        hidden_dim = out_shape[-1] if isinstance(out_shape[-1], int) else 0
        return np.empty((0, hidden_dim), dtype=np.float32)

    batches: list[npt.NDArray[np.float32]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encodings = tokenizer.encode_batch(batch)

        attention_mask_i64 = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
        feed: dict[str, npt.NDArray[np.int64]] = {}
        if "input_ids" in input_names:
            feed["input_ids"] = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        if "attention_mask" in input_names:
            feed["attention_mask"] = attention_mask_i64
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)

        raw_hidden = session.run([output_name], feed)[0]
        last_hidden = np.asarray(raw_hidden, dtype=np.float32)

        mask = attention_mask_i64[:, :, np.newaxis].astype(np.float32)
        summed = np.sum(last_hidden * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        normalized = (pooled / norms).astype(np.float32, copy=False)
        batches.append(normalized)

    return np.concatenate(batches, axis=0)


def train_tier1(
    splits_dir: Path,
    artifacts_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    onnx_filename: str = DEFAULT_ONNX_FILENAME,
    max_length: int = 128,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the Tier-1 logistic regression head and persist encoder/head/val artifacts."""
    encoder_dir = artifacts_dir / "encoder"
    tokenizer_path = _download_artifact(model_id, TOKENIZER_FILENAME, encoder_dir)
    onnx_path = _download_artifact(model_id, onnx_filename, encoder_dir)

    tokenizer = _build_tokenizer(tokenizer_path, max_length=max_length)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Strictly read only train and val splits; never touch test.jsonl during training.
    _, train_texts, train_labels = _load_split(splits_dir / "train.jsonl")
    val_ids, val_texts, val_labels = _load_split(splits_dir / "val.jsonl")

    train_emb = encode_texts(train_texts, tokenizer, session, batch_size=batch_size)
    val_emb = encode_texts(val_texts, tokenizer, session, batch_size=batch_size)

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(train_emb, train_labels)

    raw_val_logits = val_emb @ clf.coef_.T + clf.intercept_
    decision_scores = clf.decision_function(val_emb)
    assert np.allclose(raw_val_logits, decision_scores, atol=1e-4), (
        "Serving linear head math does not match sklearn decision_function."
    )

    coef = np.asarray(clf.coef_, dtype=np.float32)
    intercept = np.asarray(clf.intercept_, dtype=np.float32)
    classes = np.asarray(clf.classes_, dtype=np.int64)
    val_logits = (val_emb @ coef.T + intercept).astype(np.float32)
    val_preds = classes[np.argmax(val_logits, axis=1)]
    val_accuracy = float(np.mean(val_preds == val_labels))

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        artifacts_dir / "linear_head.npz",
        coef=coef,
        intercept=intercept,
        classes=classes,
    )
    np.savez(
        artifacts_dir / "val_logits.npz",
        logits=val_logits,
        labels=val_labels,
        ids=np.asarray(val_ids, dtype=str),
    )

    metadata: dict[str, Any] = {
        "model_id": model_id,
        "onnx_filename": onnx_filename,
        "max_length": max_length,
        "embedding_dim": int(train_emb.shape[1]),
        "num_labels": int(classes.shape[0]),
        "val_accuracy": val_accuracy,
        "seed": seed,
        "train_rows": len(train_texts),
        "val_rows": len(val_texts),
    }
    (artifacts_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Tier-1 ONNX encoder and train a linear classifier head on Banking77."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory containing train.jsonl and val.jsonl.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts/tier1"),
        help="Directory where encoder files, linear head, val logits, and metadata are saved.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Hugging Face repository ID for the ONNX encoder and tokenizer.",
    )
    parser.add_argument(
        "--onnx-filename",
        type=str,
        default=DEFAULT_ONNX_FILENAME,
        help="Path to the ONNX model file inside the Hugging Face repository.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length for truncation and padding.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for ONNX encoding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for LogisticRegression.",
    )
    args = parser.parse_args()

    metadata = train_tier1(
        splits_dir=args.splits_dir,
        artifacts_dir=args.artifacts_dir,
        model_id=args.model_id,
        onnx_filename=args.onnx_filename,
        max_length=args.max_length,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(
        f"Tier-1 training complete | embedding_dim={metadata['embedding_dim']} | "
        f"val_accuracy={metadata['val_accuracy']:.4f} | "
        f"output_dir={args.artifacts_dir}"
    )


if __name__ == "__main__":
    main()
