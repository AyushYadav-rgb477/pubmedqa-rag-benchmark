"""Verify a completed seed before including it in a training summary."""

from collections.abc import Sequence
from pathlib import Path

from biomedqa.data.pubmedqa import Example
from biomedqa.fileio import read_json
from biomedqa.hashing import ids_checksum, sha256_file
from biomedqa.io import read_predictions
from biomedqa.scoring.metrics import score
from biomedqa.scoring.report import gold_labels


def seed_identity(
    seed: int, config_hash: str, revision: str, train: Sequence[Example], dev: Sequence[Example]
) -> dict:
    return {
        "seed": seed,
        "config_hash": config_hash,
        "dataset_revision": revision,
        "train_sha256": ids_checksum(e.pmid for e in train),
        "dev_sha256": ids_checksum(e.pmid for e in dev),
    }


def manifest(folder: Path, checkpoint: Path | None) -> dict:
    files = {
        name: sha256_file(folder / name)
        for name in ("run.json", "dev_predictions.jsonl", "dev_metrics.json")
    }
    weights = {}
    if checkpoint is not None:
        weights = {p.name: sha256_file(p) for p in checkpoint.iterdir() if p.is_file()}
        if (
            "config.json" not in weights
            or not {"tokenizer.json", "vocab.txt"} & weights.keys()
            or not {"model.safetensors", "pytorch_model.bin"} & weights.keys()
            or any((checkpoint / name).stat().st_size == 0 for name in weights)
        ):
            raise ValueError("incomplete classifier checkpoint")
    return {"files": files, "checkpoint": weights}


def resume_seed(
    folder: Path, checkpoint: Path | None, identity: dict, dev: Sequence[Example]
) -> dict | None:
    """Only a new output location may start training. Never overwrite uncertain results."""
    if not folder.exists() and (checkpoint is None or not checkpoint.exists()):
        return None
    try:
        saved = read_json(folder / "complete.json")
        if saved != manifest(folder, checkpoint):
            raise ValueError("artifact hashes or checkpoint settings changed")
        run = read_json(folder / "run.json")
        if any(run[k] != v for k, v in identity.items()):
            raise ValueError("training inputs changed")
        metrics = read_json(folder / "dev_metrics.json")
        preds = read_predictions(folder / "dev_predictions.jsonl")
        gold = gold_labels(dev)
        if {p.id: p.gold for p in preds} != gold:
            raise ValueError("dev labels or IDs changed")
        if any(
            p.config_hash != identity["config_hash"] or p.system != run["system"] for p in preds
        ):
            raise ValueError("prediction metadata mismatch")
        actual = score([gold[p.id] for p in preds], [p.predicted for p in preds])
        if (
            metrics["predictions_sha256"] != saved["files"]["dev_predictions.jsonl"]
            or metrics["config_hash"] != identity["config_hash"]
            or metrics["best_epoch"] != run["best_epoch"]
            or any(metrics[k] != v for k, v in actual.items())
        ):
            raise ValueError("metrics do not match predictions")
        return metrics
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Cannot resume {folder}: {exc}. Use fresh --out and "
            "--checkpoint-dir paths or restore the original artifacts."
        ) from exc
