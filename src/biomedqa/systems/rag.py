"""Dev-only RAG reader over frozen Phase 3 rankings."""

import math

import numpy as np

from biomedqa.config import resolve
from biomedqa.data.splits import DEFAULT_SPLITS_FILE, load_split_ids
from biomedqa.fileio import read_json, write_json
from biomedqa.hashing import config_hash, sha256_bytes, sha256_file
from biomedqa.io import read_predictions
from biomedqa.llm.cache import CachedClient
from biomedqa.prompts import v1
from biomedqa.retrieval import evaluate, fuse, rank, ranked_evidence
from biomedqa.scoring.bootstrap import DEFAULT_RESAMPLES, DEFAULT_SEED, resampled_metrics
from biomedqa.scoring.metrics import encode, score
from biomedqa.scoring.paired import compare_runs
from biomedqa.scoring.report import gold_labels
from biomedqa.systems.runner import llm_run_hash, run_llm_split

DEPTHS = (1, 3, 5)
CONDITIONS = [("hybrid", k) for k in DEPTHS] + [("bm25", 3), ("dense", 3)]
BUDGET = 4096
RESERVE = 512


def load_rankings(folder, questions, expected):
    """Read only the allowlisted retrieval files and validate their provenance."""
    manifest = read_json(folder / "comparison.json")
    for name in ("corpus.json", "retrieval.json", "rankings.json"):
        if sha256_file(folder / name) != manifest["files"][name]:
            raise ValueError(f"changed Phase 3 artifact {name}")
    source = read_json(folder / "corpus.json")
    rankings = read_json(folder / "rankings.json")
    metrics = read_json(folder / "retrieval.json")
    if (
        source["config"] != expected
        or source["questions_sha256"] != config_hash(questions)
        or metrics["metrics"] != manifest["retrieval"]
    ):
        raise ValueError("Phase 3 inputs differ from the registered run")
    docs = source["documents"]
    for method in ("bm25", "dense", "hybrid"):
        rows = rankings[method]
        if set(rows) != set(questions) or evaluate(rows, docs) != metrics["metrics"][method]:
            raise ValueError("invalid retrieval coverage or metrics")
        for hits in rows.values():
            if (
                len(hits) > 100
                or any(p not in docs or not math.isfinite(s) for p, s in hits)
                or hits != [list(pair) for pair in rank(dict(hits), 100)]
            ):
                raise ValueError("invalid or unordered hits")
    for p in questions:
        merged = fuse(rankings["bm25"][p], rankings["dense"][p], 100, expected["rrf_offset"])
        if rankings["hybrid"][p] != [list(pair) for pair in merged]:
            raise ValueError("hybrid rank mismatch")
    return rankings, source, manifest


def references(dev, cfg, phase3, root=None):
    root = root or resolve("results/llm")
    runs = {}
    for system in ("closed_book", "oracle"):
        folder = root / system
        path = folder / "dev_predictions.jsonl"
        meta = read_json(folder / "dev_run.json")
        metrics = read_json(folder / "dev_metrics.json")
        rows = read_predictions(path)
        if (
            meta["config"] != cfg
            or meta["prompt_template_sha256"] != v1.template_hash()
            or sha256_file(path) != metrics["predictions_sha256"]
            or (system == "closed_book" and sha256_file(path) != phase3["v1_sha256"])
            or {p.id: p.gold for p in rows} != gold_labels(dev)
            or any(
                p.system != system
                or p.config_hash != meta["config_hash"]
                or p.evidence_ids != ((p.id,) if system == "oracle" else ())
                for p in rows
            )
        ):
            raise ValueError(f"invalid V1 {system} reference")
        runs[system] = rows
    return runs


def paired_stats(base, rows):
    ids = sorted(p.id for p in base)
    result = compare_runs(base, rows, ids)

    def metrics(preds):
        index = {p.id: p for p in preds}
        gold = [index[i].gold for i in ids]
        labels = [index[i].predicted for i in ids]
        return score(gold, labels), resampled_metrics(
            *encode(gold, labels), DEFAULT_RESAMPLES, DEFAULT_SEED
        )

    before, a = metrics(base)
    after, b = metrics(rows)
    result["macro_f1_delta_pp"] = 100 * (after["macro_f1"] - before["macro_f1"])
    result["ci95_pp"] = {
        name: np.percentile(100 * (new - old), [2.5, 97.5]).tolist()
        for name, old, new in zip(("accuracy", "macro_f1"), a, b, strict=True)
    }
    return result


def selected_depth(runs):
    return max(DEPTHS, key=lambda k: runs[f"hybrid_k{k}"]["macro_f1"])


def packing_report(rows, requested):
    audit = {}
    for p in rows:
        wanted = requested[p.id]
        shown = list(p.evidence_ids)
        if shown != wanted[: len(shown)]:
            raise ValueError("evidence order differs from retrieval")
        audit[p.id] = {
            "requested": wanted,
            "included": shown,
            "gold_requested": p.id in wanted,
            "gold_included": p.id in shown,
            "correct": p.correct,
            "cited_pmids": [shown[n - 1] for n in p.citations if 1 <= n <= len(shown)],
        }
    return audit, {
        "gold_retrieved": sum(a["gold_requested"] for a in audit.values()),
        "gold_included": sum(a["gold_included"] for a in audit.values()),
        "truncated_questions": sum(a["requested"] != a["included"] for a in audit.values()),
        "wrong_with_gold": sum(a["gold_included"] and not a["correct"] for a in audit.values()),
        "wrong_without_gold": sum(
            not a["gold_included"] and not a["correct"] for a in audit.values()
        ),
        "empty_context": sum(not a["included"] for a in audit.values()),
    }


def run_reader(client, dev, docs, inputs, cfg, refs, cache, out, splits_file=DEFAULT_SPLITS_FILE):
    rankings, source, manifest = inputs
    if sorted(e.pmid for e in dev) != sorted(load_split_ids("dev", splits_file)):
        raise ValueError("unexpected dev IDs")
    if {p: sha256_bytes(t.encode()) for p, t in docs.items()} != source["documents"]:
        raise ValueError("reconstructed corpus differs from Phase 3")
    if (
        cfg["prompt_version"] != "v1"
        or client.generation.max_new_tokens != RESERVE
        or client.model.config.max_position_embeddings < BUDGET
    ):
        raise ValueError("expected V1 reader and registered budget")
    report = {
        "runs": {},
        "files": {},
        "inputs": manifest["files"]["rankings.json"],
        "references": {
            k: score([p.gold for p in rows], [p.predicted for p in rows])
            for k, rows in refs.items()
        },
    }
    runs = dict(refs)
    for method, k in CONDITIONS:
        name = f"{method}_k{k}"
        folder = out / name
        settings = {
            **cfg,
            "method": method,
            "k": k,
            "budget": BUDGET,
            "phase3": {f: manifest["files"][f] for f in ("corpus.json", "rankings.json")},
        }
        prior = folder / "dev_run.json"
        if prior.exists() and read_json(prior)["config_hash"] != llm_run_hash(settings, name):
            raise ValueError("incompatible prior RAG run")
        hits = rankings[method]
        evidence = ranked_evidence(hits, docs, client.tokenizer, k, BUDGET, RESERVE)
        metrics = run_llm_split(
            name,
            "dev",
            dev,
            CachedClient(client, cache, "v1"),
            settings,
            folder,
            splits_file=splits_file,
            evidence=evidence,
        )
        path = folder / "dev_predictions.jsonl"
        if sha256_file(path) != metrics["predictions_sha256"]:
            raise ValueError("RAG predictions changed")
        rows = read_predictions(path)
        runs[name] = rows
        audit, packing = packing_report(rows, {p: [i for i, _ in r[:k]] for p, r in hits.items()})
        write_json(folder / "packing.json", audit)
        report["runs"][name] = {
            **{
                m: metrics[m]
                for m in ("accuracy", "macro_f1", "per_class", "n_parse_failures", "llm")
            },
            "packing": packing,
            "vs_closed": paired_stats(refs["closed_book"], rows),
            "vs_oracle": paired_stats(refs["oracle"], rows),
        }
        for suffix in ("dev_predictions.jsonl", "dev_metrics.json", "dev_run.json", "packing.json"):
            report["files"][f"{name}/{suffix}"] = sha256_file(folder / suffix)
    report["selected_hybrid_k"] = selected_depth(report["runs"])
    report["hybrid_k3_vs"] = {
        m: paired_stats(runs[m + "_k3"], runs["hybrid_k3"]) for m in ("bm25", "dense")
    }
    write_json(out / "comparison.json", report)
    return runs, report
