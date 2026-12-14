"""Train PubMedBERT for every registered seed and write dev results (GPU / Colab).

Usage:
    python scripts/train_classifier.py --config configs/classifier.yaml \
        --out results/classifier-verified --checkpoint-dir /content/drive/MyDrive/ckpt/verified

For each seed writes <out>/seed<k>/{dev_predictions.jsonl, dev_metrics.json, run.json}; finally
<out>/summary.json with mean and std over seeds. Only seeds with verified manifests
are skipped after a Colab disconnect. Only train and dev are touched.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from biomedqa.env import configure_safe_env

configure_safe_env()

from biomedqa.classifier.core import (  # noqa: E402
    probs_to_predictions,
    run_config_hash,
    summarize_seeds,
)
from biomedqa.classifier.resume import manifest, resume_seed, seed_identity  # noqa: E402
from biomedqa.config import load_config, resolve  # noqa: E402
from biomedqa.data.pubmedqa import labeled_loader  # noqa: E402
from biomedqa.data.splits import DEFAULT_SPLITS_FILE, get_split_examples  # noqa: E402
from biomedqa.fileio import write_json  # noqa: E402
from biomedqa.hashing import config_hash, sha256_file  # noqa: E402
from biomedqa.io import write_predictions  # noqa: E402
from biomedqa.scoring.report import gold_labels, score_split  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/classifier.yaml")
    ap.add_argument("--out", default="results/classifier-verified")
    ap.add_argument("--checkpoint-dir", default=None, help="where best weights go (not git)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: from config")
    ap.add_argument("--splits-file", default=DEFAULT_SPLITS_FILE)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(resolve(args.config))
    data_cfg = load_config(resolve(cfg["data_config"]))
    revision = data_cfg["dataset"]["revision"]
    load_rows = labeled_loader(revision, cache_dir=args.cache_dir)
    train = get_split_examples("train", load_rows, args.splits_file)
    dev = get_split_examples("dev", load_rows, args.splits_file)
    print(f"train={len(train)} dev={len(dev)}", flush=True)

    from biomedqa.classifier.train import train_one_seed  # heavy imports
    from biomedqa.env import collect_versions

    out = Path(args.out)
    if args.checkpoint_dir and Path(args.checkpoint_dir).resolve() == out.resolve():
        ap.error("checkpoint and output directories must differ")
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    per_seed: dict[int, dict] = {}
    for seed in seeds:
        sdir = out / f"seed{seed}"
        ckpt = Path(args.checkpoint_dir) / f"seed{seed}" if args.checkpoint_dir else None
        h = run_config_hash(cfg, seed)
        identity = seed_identity(seed, h, revision, train, dev)
        cached = resume_seed(sdir, ckpt, identity, dev)
        if cached is not None:
            print(f"seed {seed}: verified existing results, skipping", flush=True)
            per_seed[seed] = cached
            continue

        out.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            stage = Path(stack.enter_context(TemporaryDirectory(dir=out)))
            seed_dir = stage / "results"
            pending = None
            if ckpt is not None:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                pending = Path(stack.enter_context(TemporaryDirectory(dir=ckpt.parent))) / "weights"
            res = train_one_seed(cfg, train, dev, seed, checkpoint_dir=pending)
            preds = probs_to_predictions(
                dev,
                res["dev_probs"],
                system=cfg["system"],
                cfg_hash=h,
                extra={"seed": seed, "epoch": res["best_epoch"]},
            )
            pred_path = seed_dir / "dev_predictions.jsonl"
            report = score_split(preds, "dev", args.splits_file, gold=gold_labels(dev))
            write_predictions(pred_path, preds)
            report["predictions_file"] = pred_path.name
            report["predictions_sha256"] = sha256_file(pred_path)
            report["best_epoch"] = res["best_epoch"]
            write_json(
                seed_dir / "run.json",
                {
                    "system": cfg["system"],
                    **identity,
                    "config": cfg,
                    "best_epoch": res["best_epoch"],
                    "history": res["history"],
                    "train_seconds": res["train_seconds"],
                    "device": res["device"],
                    "checkpoint_saved": ckpt is not None,
                    "versions": collect_versions(),
                },
            )
            write_json(seed_dir / "dev_metrics.json", report)
            write_json(seed_dir / "complete.json", manifest(seed_dir, pending))
            if pending is not None and ckpt is not None:
                pending.rename(ckpt)
            try:
                seed_dir.rename(sdir)
            except OSError:
                if pending is not None and ckpt is not None:
                    ckpt.rename(pending)
                raise
            per_seed[seed] = report

    summary = summarize_seeds(per_seed)
    summary.update(
        {
            "system": cfg["system"],
            "split": "dev",
            "config_hash_without_seed": config_hash({k: v for k, v in cfg.items() if k != "seeds"}),
            "note": "Dev selects the epoch and is also reported: optimistic (protocol section 3).",
        }
    )
    write_json(out / "summary.json", summary)
    print(
        f"dev macro-F1 {summary['macro_f1']['mean']:.4f} +/- {summary['macro_f1']['std']:.4f}; "
        f"accuracy {summary['accuracy']['mean']:.4f} +/- {summary['accuracy']['std']:.4f} "
        f"over {summary['n_seeds']} seeds",
        flush=True,
    )


if __name__ == "__main__":
    main()
