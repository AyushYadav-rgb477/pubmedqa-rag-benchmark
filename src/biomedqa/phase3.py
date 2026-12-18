"""Run manifests and verified comparisons for Phase 3."""

from importlib.metadata import version

import numpy as np

from biomedqa.env import collect_versions
from biomedqa.fileio import read_json, write_json
from biomedqa.hashing import config_hash, sha256_bytes, sha256_file
from biomedqa.io import read_predictions
from biomedqa.retrieval import BM25, dense_search, encode, evaluate, fuse
from biomedqa.scoring.metrics import score
from biomedqa.scoring.paired import compare_runs

MODELS = ("qwen", "smol")
ARMS = ("neutral", "abc", "permuted", "calibrated")
METHODS = ("bm25", "dense", "hybrid")


def article_vectors(docs, cfg, cache):
    key = config_hash(
        {
            "docs": list(docs),
            "text": config_hash(docs),
            "encoder": cfg["article"],
            "batch": cfg["batch_size"],
            "format": "empty-title-cls-v1",
        }
    )
    path = cache / f"{key}.npy"
    marker = path.with_suffix(".json")
    if path.exists() and marker.exists() and sha256_file(path) == read_json(marker)["sha256"]:
        return np.load(path, allow_pickle=False)
    vectors = encode(list(docs.values()), cfg["article"], cfg["batch_size"], articles=True)
    cache.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, vectors, allow_pickle=False)
    temp.replace(path)
    write_json(marker, {"sha256": sha256_file(path)})
    return vectors


def retrieve(docs, questions, cfg, cache, out):
    depth = cfg["depth"]
    if depth != 100 or not docs or not questions or any(not q.strip() for q in questions.values()):
        raise ValueError("invalid retrieval inputs")
    lexical = BM25(docs)
    sparse = {p: lexical.search(q, depth) for p, q in questions.items()}
    print("BM25", evaluate(sparse, docs), flush=True)
    articles = article_vectors(docs, cfg, cache)
    queries = encode(list(questions.values()), cfg["query"], cfg["batch_size"])
    dense = dict(zip(questions, dense_search(list(docs), articles, queries, depth), strict=True))
    hybrid = {p: fuse(sparse[p], dense[p], depth, cfg["rrf_offset"]) for p in questions}
    runs = {"bm25": sparse, "dense": dense, "hybrid": hybrid}
    source = {
        "config": cfg,
        "source": "qiaojin/PubMedQA",
        "subsets": ["pqa_labeled", "pqa_unlabeled"],
        "usage": "See PubMedQA dataset card and NLM copyright notice. No abstract redistribution.",
        "text": "context paragraphs, whitespace collapsed, no titles",
        "documents": {p: sha256_bytes(t.encode()) for p, t in docs.items()},
        "questions_sha256": config_hash(questions),
        "index_sha256": sha256_bytes(articles.tobytes()),
        "versions": collect_versions(),
        "faiss": version("faiss-cpu"),
    }
    write_json(out / "corpus.json", source)
    write_json(out / "rankings.json", runs)
    metrics = {k: evaluate(v, docs) for k, v in runs.items()}
    write_json(
        out / "retrieval.json",
        {
            "metrics": metrics,
            "files": {name: sha256_file(out / name) for name in ("corpus.json", "rankings.json")},
        },
    )
    print(metrics, flush=True)
    return runs


def summarize(out, gold, baseline):
    retrieval = read_json(out / "retrieval.json")
    if set(retrieval["files"]) != {"corpus.json", "rankings.json"}:
        raise ValueError("unexpected retrieval manifest")
    for name, h in retrieval["files"].items():
        if sha256_file(out / name) != h:
            raise ValueError(f"changed retrieval file {name}")
    source = read_json(out / "corpus.json")
    rankings = read_json(out / "rankings.json")
    for method in METHODS:
        rows = rankings[method]
        for hits in rows.values():
            ids = [p for p, _ in hits]
            if (
                len(ids) > 100
                or len(set(ids)) != len(ids)
                or any(p not in source["documents"] for p in ids)
            ):
                raise ValueError("invalid ranking")
        if (
            set(rows) != set(gold)
            or evaluate(rows, source["documents"]) != retrieval["metrics"][method]
        ):
            raise ValueError("inconsistent retrieval run")
    files = {**retrieval["files"], "retrieval.json": sha256_file(out / "retrieval.json")}
    runs = {}
    for name, folder in [("v1", baseline)] + [
        (f"{m}/{a}", out / m / a) for m in MODELS for a in ARMS
    ]:
        path = folder / "dev_predictions.jsonl"
        metrics = read_json(folder / "dev_metrics.json")
        info = read_json(folder / "dev_run.json")
        preds = read_predictions(path)
        if (
            sha256_file(path) != metrics["predictions_sha256"]
            or len(preds) != len(gold)
            or {p.id: p.gold for p in preds} != gold
            or any(
                p.system != "closed_book" or p.evidence_ids or p.config_hash != info["config_hash"]
                for p in preds
            )
        ):
            raise ValueError(f"inconsistent predictions for {name}")
        if name != "v1":
            cfg = info["config"]
            expected = source["config"]["models"][folder.parent.name]
            if (
                any(cfg["model"][k] != expected[k] for k in ("name", "revision"))
                or cfg["questions_sha256"] != source["questions_sha256"]
                or cfg["dataset_revision"] != source["config"]["revision"]
                or cfg["arm"] != folder.name
                or config_hash(cfg) != info["config_hash"]
            ):
                raise ValueError("control configuration mismatch")
            for f in (path, folder / "dev_metrics.json", folder / "dev_run.json"):
                files[f.relative_to(out).as_posix()] = sha256_file(f)
        recomputed = score([p.gold for p in preds], [p.predicted for p in preds])
        if any(metrics[k] != v for k, v in recomputed.items()):
            raise ValueError("metrics mismatch")
        if name == "v1":
            reference = preds
        else:
            diff = compare_runs(reference, preds, list(gold))
            diff.update(
                baseline="v1",
                candidate=name,
                macro_f1_delta_pp=100 * (metrics["macro_f1"] - runs["v1"]["macro_f1"]),
            )
            recomputed["versus_v1"] = diff
        runs[name] = recomputed
    report = {
        "files": files,
        "runs": runs,
        "retrieval": retrieval["metrics"],
        "v1_sha256": sha256_file(baseline / "dev_predictions.jsonl"),
    }
    write_json(out / "comparison.json", report)
    return report
