"""Exercise the real training CLI with a synthetic source and fake trainer."""

import runpy
from dataclasses import replace

import pytest

from biomedqa.classifier import train
from biomedqa.classifier.resume import resume_seed, seed_identity
from biomedqa.config import resolve
from biomedqa.data import pubmedqa
from biomedqa.data.splits import Splits, write_splits
from biomedqa.fileio import read_json, staged_outputs


def test_verified_resume(tmp_path, monkeypatch, row_factory):
    split = tmp_path / "split.json"
    write_splits(split, Splits(("11",), ("12",), ("13",)), {})
    rows = pubmedqa.examples_by_pmid([row_factory(11), row_factory(12)])

    def loader(*args, **kwargs):
        def load(ids, **kw):
            return {i: rows[i] for i in ids}

        return load

    calls = []

    def fake_train(cfg, training, dev, seed, checkpoint_dir):
        calls.append(seed)
        checkpoint_dir.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (checkpoint_dir / name).write_bytes(b"fake")
        return dict(dev_probs=[[1, 0, 0]], best_epoch=1, history=[], train_seconds=0, device="cpu")

    monkeypatch.setattr(pubmedqa, "labeled_loader", loader)
    monkeypatch.setattr(train, "train_one_seed", fake_train)
    main = runpy.run_path(str(resolve("scripts/train_classifier.py")))["main"]
    out = tmp_path / "out"
    weights = tmp_path / "weights"
    args = [
        "--out",
        str(out),
        "--checkpoint-dir",
        str(weights),
        "--seeds",
        "0",
        "--splits-file",
        str(split),
    ]
    main(args)
    folder = out / "seed0"
    ckpt = weights / "seed0"
    main(args)
    assert calls == [0]
    run = read_json(folder / "run.json")
    dev = [rows["12"]]
    identity = seed_identity(0, run["config_hash"], run["dataset_revision"], [rows["11"]], dev)
    for key in identity:
        with pytest.raises(ValueError, match="training inputs"):
            resume_seed(folder, ckpt, {**identity, key: "changed"}, dev)
    with pytest.raises(ValueError, match="dev labels"):
        resume_seed(folder, ckpt, identity, [replace(dev[0], label="no")])
    for path in (
        folder / "dev_predictions.jsonl",
        folder / "dev_metrics.json",
        folder / "run.json",
        ckpt / "model.safetensors",
    ):
        original = path.read_bytes()
        path.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="Cannot resume"):
            main(args)
        path.write_bytes(original)
    (ckpt / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        main(args)
    assert calls == [0]


def test_legacy_metrics_do_not_skip_training(tmp_path):
    (tmp_path / "dev_metrics.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="fresh"):
        resume_seed(tmp_path, None, {}, [])


def test_publication_rollback(tmp_path):
    predictions, metrics = tmp_path / "predictions", tmp_path / "metrics"
    for path in (predictions, metrics):
        path.write_bytes(b"previous")
    with pytest.raises(FileNotFoundError), staged_outputs(predictions, metrics) as stage:
        (stage / predictions.name).write_bytes(b"new")
        # Simulate an interrupted writer with no staged completion marker.
    assert predictions.read_bytes() == metrics.read_bytes() == b"previous"
