"""Run one Phase 3 stage in a fresh process to release GPU memory between models."""

import argparse
from pathlib import Path

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import labeled_loader
from biomedqa.data.splits import get_split_examples, read_splits
from biomedqa.env import configure_safe_env
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.factory import make_client
from biomedqa.phase3 import MODELS, retrieve, summarize
from biomedqa.retrieval import load_corpus
from biomedqa.scoring.report import gold_labels
from biomedqa.systems.controls import run_controls


def main():
    configure_safe_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["retrieve", *MODELS, "compare"])
    parser.add_argument("--out", type=Path, default=Path("results/phase3"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/phase3"))
    parser.add_argument("--hf-cache-dir")
    args = parser.parse_args()
    cfg = load_config(resolve("configs/phase3.yaml"))
    llm = load_config(resolve("configs/llm.yaml"))
    revision = load_config(resolve(llm["data_config"]))["dataset"]["revision"]
    cfg.update(revision=revision, models={"qwen": llm["model"], "smol": cfg.pop("alternative")})
    splits = read_splits()
    if (len(splits.train), len(splits.dev)) != (400, 100):
        raise ValueError("unexpected split sizes")
    dev = get_split_examples("dev", labeled_loader(revision, args.hf_cache_dir))
    if args.stage == "retrieve":
        docs = load_corpus(revision, splits, cfg["distractors"], args.hf_cache_dir)
        retrieve(docs, {e.pmid: e.question for e in dev}, cfg, args.cache_dir / "vectors", args.out)
    elif args.stage in MODELS:
        llm["model"] = cfg["models"][args.stage]
        run_controls(
            make_client(llm),
            dev,
            ResponseCache(args.cache_dir / "controls"),
            args.out / args.stage,
            revision,
        )
    else:
        summarize(args.out, gold_labels(dev), resolve("results/llm/closed_book"))


if __name__ == "__main__":
    main()
