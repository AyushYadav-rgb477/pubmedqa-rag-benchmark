"""Run the four registered V3 dev conditions in one model session."""

import argparse
from pathlib import Path

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import labeled_loader
from biomedqa.data.splits import DEFAULT_SPLITS_FILE, get_split_examples
from biomedqa.env import configure_safe_env
from biomedqa.fileio import write_json
from biomedqa.hashing import ids_checksum, sha256_file
from biomedqa.io import read_predictions
from biomedqa.llm.cache import CachedClient, ResponseCache
from biomedqa.llm.factory import make_client
from biomedqa.prompts import v3
from biomedqa.scoring.paired import compare_runs
from biomedqa.systems.llm import EVIDENCE
from biomedqa.systems.runner import run_llm_split

SYSTEMS = ("closed_book", "oracle")


def check_budget(client, dev, conditions):
    """Preflight all inputs before spending GPU time on any generation."""
    limit = client.model.config.max_position_embeddings
    peak = 0
    for _, system, demos in conditions:
        for ex in dev:
            _, docs = EVIDENCE[system](ex)
            messages = v3.build_messages(ex.question, docs, demos)
            tokens = client.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            peak = max(peak, len(tokens))
            if len(tokens) + client.generation.max_new_tokens > limit:
                raise ValueError(f"context budget exceeded for {system} PMID {ex.pmid}")
    return {"max_input_tokens": peak, "context_limit": limit}


def run_experiment(client, train, dev, cfg, out, cache, splits_file):
    demos = v3.select_demos(train, dev)
    conditions = [
        (arm, system, shots)
        for arm, shots in (("zero_shot", ()), ("six_shot", demos))
        for system in SYSTEMS
    ]
    budget = check_budget(client, dev, conditions)
    print("Prompt token check", budget, flush=True)
    ids = [e.pmid for e in dev]
    cfg = {
        **cfg,
        "prompt_version": "v3",
        "train_sha256": ids_checksum(e.pmid for e in train),
        "dev_sha256": ids_checksum(ids),
    }
    summary = {"budget": budget, "runs": {}, "six_minus_zero": {}, "files": {}}
    predictions = {}
    for arm, system, shots in conditions:
        key = f"{arm}/{system}"
        folder = out / key
        print(f"Starting {key}", flush=True)
        report = run_llm_split(
            system,
            "dev",
            dev,
            CachedClient(client, cache, "v3"),
            cfg,
            folder,
            splits_file=splits_file,
            demos=shots,
        )
        path = folder / "dev_predictions.jsonl"
        if sha256_file(path) != report["predictions_sha256"]:
            raise ValueError(f"changed predictions for {key}")
        predictions[arm, system] = read_predictions(path)
        for file in (path, folder / "dev_run.json", folder / "dev_metrics.json"):
            summary["files"][file.relative_to(out).as_posix()] = sha256_file(file)
        summary["runs"][key] = {
            **{k: report[k] for k in ("macro_f1", "accuracy", "per_class", "n_parse_failures")},
            "fabricated_citations": report["llm"]["n_fabricated_citations"],
        }
    for system in SYSTEMS:
        paired = compare_runs(
            predictions["zero_shot", system], predictions["six_shot", system], ids
        )
        paired.update(baseline="zero_shot", candidate="six_shot")
        paired["macro_f1_delta_pp"] = 100 * (
            summary["runs"][f"six_shot/{system}"]["macro_f1"]
            - summary["runs"][f"zero_shot/{system}"]["macro_f1"]
        )
        summary["six_minus_zero"][system] = paired
    write_json(out / "comparison.json", summary)
    return summary


def main():
    configure_safe_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/llm/v3"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/llm"))
    parser.add_argument("--hf-cache-dir")
    args = parser.parse_args()
    cfg = load_config(resolve("configs/llm.yaml"))
    revision = load_config(resolve(cfg["data_config"]))["dataset"]["revision"]
    cfg.update(dataset_revision=revision, prompt_version="v3")
    load = labeled_loader(revision, cache_dir=args.hf_cache_dir)
    train = get_split_examples("train", load)
    dev = get_split_examples("dev", load)
    if (len(train), len(dev)) != (400, 100):
        raise ValueError("unexpected training or dev split size")
    run_experiment(
        make_client(cfg),
        train,
        dev,
        cfg,
        args.out,
        ResponseCache(args.cache_dir),
        DEFAULT_SPLITS_FILE,
    )


if __name__ == "__main__":
    main()
