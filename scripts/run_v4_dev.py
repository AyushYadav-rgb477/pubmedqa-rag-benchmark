"""Run all four closed-book V4 diagnostics with a single model load."""

import argparse
from pathlib import Path

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import labeled_loader
from biomedqa.data.splits import get_split_examples
from biomedqa.env import configure_safe_env
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.factory import make_client
from biomedqa.systems.v4 import run_experiment


def main():
    configure_safe_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/llm/v4"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/llm/v4"))
    parser.add_argument("--hf-cache-dir")
    args = parser.parse_args()
    cfg = load_config(resolve("configs/v4.yaml"))
    base = load_config(resolve(cfg["base"]))
    base["generation"]["max_new_tokens"] = cfg["max_new_tokens"]
    revision = load_config(resolve(base["data_config"]))["dataset"]["revision"]
    cfg["dataset_revision"] = revision
    load = labeled_loader(revision, cache_dir=args.hf_cache_dir)
    train = get_split_examples("train", load)
    dev = get_split_examples("dev", load)
    if (len(train), len(dev)) != (400, 100):
        raise ValueError("unexpected training or dev split size")
    run_experiment(make_client(base), train, dev, cfg, args.out, ResponseCache(args.cache_dir))


if __name__ == "__main__":
    main()
