"""Score a prediction file against a split, with the test-set lock and completeness checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import Example, labeled_loader
from biomedqa.data.splits import DEFAULT_SPLITS_FILE, get_split_examples, read_splits
from biomedqa.guard import check_ids_not_test, check_split_access
from biomedqa.hashing import sha256_file
from biomedqa.io import read_predictions
from biomedqa.schema import Prediction
from biomedqa.scoring.bootstrap import DEFAULT_RESAMPLES, DEFAULT_SEED, bootstrap_ci
from biomedqa.scoring.metrics import score


def score_records(
    preds: Sequence[Prediction],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    golds = [p.gold for p in preds]
    predicted = [p.predicted for p in preds]
    return {
        **score(golds, predicted),
        "bootstrap": bootstrap_ci(golds, predicted, n_resamples=n_resamples, seed=seed),
    }


def gold_labels(examples: Sequence[Example]) -> dict[str, str]:
    return {e.pmid: e.label for e in examples}


def reference_gold(
    split: str, splits_file: str | Path = DEFAULT_SPLITS_FILE, *, allow_test: bool = False
) -> dict[str, str]:
    revision = load_config(resolve("configs/data.yaml"))["dataset"]["revision"]
    return gold_labels(
        get_split_examples(split, labeled_loader(revision), splits_file, allow_test=allow_test)
    )


def score_split(
    preds: Sequence[Prediction],
    split: str,
    splits_file: str | Path = DEFAULT_SPLITS_FILE,
    *,
    allow_test: bool = False,
    gold: Mapping[str, str] | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Score predictions for exactly the questions of ``split``.

    Raises if the test lock is violated, or if any question of the split is missing or extra:
    missing predictions are never silently dropped.
    """
    check_split_access(split, allow_test)
    splits = read_splits(splits_file)
    ids = [p.id for p in preds]
    check_ids_not_test(ids, splits.test, allow_test)
    expected = set(splits.ids(split))
    got = set(ids)
    if len(got) != len(ids):
        raise ValueError("duplicate prediction ids")
    if got != expected:
        raise ValueError(
            f"predictions do not cover split {split!r} exactly: "
            f"{len(expected - got)} missing, {len(got - expected)} extra"
        )
    systems = sorted({p.system for p in preds})
    hashes = sorted({p.config_hash for p in preds})
    if len(systems) != 1 or len(hashes) != 1:
        raise ValueError(f"mixed systems {systems} or config hashes {hashes} in one file")
    if gold is None:
        gold = reference_gold(split, splits_file, allow_test=allow_test)
    if set(gold) != expected:
        raise ValueError("reference labels do not cover the split exactly")
    for p in preds:
        if p.gold != gold[p.id]:
            raise ValueError(f"gold label mismatch for PMID {p.id}")
    return {
        "system": systems[0],
        "config_hash": hashes[0],
        "split": split,
        **score_records(preds, n_resamples=n_resamples, seed=seed),
    }


def score_file(path: str | Path, split: str, **kwargs: Any) -> dict[str, Any]:
    check_split_access(split, kwargs.get("allow_test", False))
    digest = sha256_file(path)
    report = score_split(read_predictions(path), split, **kwargs)
    report["predictions_file"] = Path(path).as_posix()
    if sha256_file(path) != digest:
        raise ValueError("prediction file changed during scoring")
    report["predictions_sha256"] = digest
    return report
