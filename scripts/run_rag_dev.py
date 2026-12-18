"""Consume Phase 3 retrieval artifacts, generate V1 answers and prepare masked review."""

import argparse
from pathlib import Path

from biomedqa.config import load_config, resolve
from biomedqa.data.pubmedqa import labeled_loader
from biomedqa.data.splits import get_split_examples, read_splits
from biomedqa.env import configure_safe_env
from biomedqa.fileio import read_json, write_json
from biomedqa.llm.cache import ResponseCache
from biomedqa.llm.factory import make_client
from biomedqa.retrieval import load_corpus
from biomedqa.scoring.claims import prepare_review, score_review
from biomedqa.systems.rag import load_rankings, references, run_reader


def main():
    configure_safe_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "generate", "score"))
    parser.add_argument("--phase3", type=Path, default=Path("results/phase3"))
    parser.add_argument("--out", type=Path, default=Path("results/rag_dev"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/rag_dev"))
    parser.add_argument("--hf-cache-dir")
    args = parser.parse_args()
    if args.stage == "score":
        folder = args.out / "review" / read_json(args.out / "review_id.json")["folder"]
        summary = score_review(folder, read_json(folder / "adjudicated.json"))
        write_json(folder / "claim_metrics.json", summary)
        print(summary)
        return
    cfg = load_config(resolve("configs/llm.yaml"))
    recipe = load_config(resolve("configs/phase3.yaml"))
    revision = load_config(resolve(cfg["data_config"]))["dataset"]["revision"]
    recipe.update(
        revision=revision, models={"qwen": cfg["model"], "smol": recipe.pop("alternative")}
    )
    dev = get_split_examples("dev", labeled_loader(revision, args.hf_cache_dir))
    if len(dev) != 100:
        raise ValueError("expected the complete dev split")
    inputs = load_rankings(args.phase3, {e.pmid: e.question for e in dev}, recipe)
    refs = references(dev, cfg, inputs[2])
    print("Verified dev questions, rankings and both V1 references", flush=True)
    if args.stage == "check":
        return
    docs = load_corpus(revision, read_splits(), recipe["distractors"], args.hf_cache_dir)
    client = make_client(cfg)
    reference = read_json(resolve("results/llm/closed_book/dev_run.json"))
    if (
        client.identity != reference["model_identity"]
        or client.effective_generation != reference["effective_generation"]
    ):
        raise ValueError("model or decoding settings differ from frozen V1")
    runs, summary = run_reader(
        client, dev, docs, inputs, cfg, refs, ResponseCache(args.cache_dir), args.out
    )
    review = prepare_review(dev, runs, args.out / "review")
    write_json(args.out / "review_id.json", {"folder": review.name})
    print("Selected hybrid depth", summary["selected_hybrid_k"])
    print("Private annotation template", review / "template.json")


if __name__ == "__main__":
    main()
