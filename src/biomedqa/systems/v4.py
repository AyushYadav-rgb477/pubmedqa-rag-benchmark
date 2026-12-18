"""Exploratory closed-book diagnostics, restricted to the registered dev IDs."""

import json
from statistics import fmean, pstdev

from biomedqa.data.splits import DEFAULT_SPLITS_FILE, load_split_ids
from biomedqa.fileio import read_json, write_json
from biomedqa.hashing import config_hash, ids_checksum, sha256_file
from biomedqa.io import read_predictions
from biomedqa.labels import INVALID, LABELS
from biomedqa.llm.cache import CachedClient
from biomedqa.llm.likelihood import LikelihoodClient, normalize
from biomedqa.prompts import v1, v3
from biomedqa.schema import PARSE_FAILED, PARSE_OK, Prediction
from biomedqa.scoring.paired import compare_runs
from biomedqa.scoring.report import gold_labels
from biomedqa.systems.runner import save_run

ONLY = "Return exactly one lowercase word: yes, no, or maybe."
FIRST = (
    "On the first line return exactly one lowercase word: yes, no, or maybe.\n"
    "On the second line give a one-sentence rationale."
)


def messages(question, arm, demos):
    instruction = FIRST if arm == "C" else ONLY
    body = v3.TASK + v3.demo_block(demos) + f"\n\nQuestion: {question}\n\n{instruction}"
    return [{"role": "system", "content": v1.SYSTEM}, {"role": "user", "content": body}]


def conditions(train, dev, count):
    arms = {"A": (), "B": (), "C": ()}
    pool = list(train)
    for i in range(count):
        demos = v3.select_demos(pool, dev)
        used = {v3.normalized(d.question) for d in demos}
        pool = [e for e in pool if v3.normalized(e.question) not in used]
        arms[f"D{i + 1}"] = demos
    return arms


def parse(arm, text):
    if arm == "B":
        scores = json.loads(text)
        probs = normalize(scores)
        return max(LABELS, key=probs.get), {"log_likelihood": scores, "probabilities": probs}
    first, _, rest = text.strip().partition("\n")
    label = (first if arm == "C" else text).strip().lower()
    extra = {"rationale": rest.strip()} if arm == "C" else {}
    return label if label in LABELS else INVALID, extra


def predict(client, arm, requests, digest):
    preds = []
    for i, (ex, prompt) in enumerate(requests, 1):
        gen = client.generate(prompt)
        label, details = parse(arm, gen.text)
        preds.append(
            Prediction(
                id=ex.pmid,
                gold=ex.label,
                predicted=label,
                raw_output=gen.text,
                parse_status=PARSE_FAILED if label == INVALID else PARSE_OK,
                system="closed_book",
                config_hash=digest,
                extra={
                    **details,
                    "arm": arm,
                    "cached": gen.cached,
                    "n_prompt_tokens": gen.n_prompt_tokens,
                    "n_output_tokens": gen.n_output_tokens,
                    "hit_max_tokens": gen.hit_max_tokens,
                },
            )
        )
        if i % 10 == 0 or i == len(requests):
            print(f"{arm} {i}/{len(requests)} cached={client.hits}", flush=True)
    return preds


def run_experiment(client, train, dev, cfg, out, cache, splits_file=DEFAULT_SPLITS_FILE):
    for split, rows in (("train", train), ("dev", dev)):
        found = [e.pmid for e in rows]
        if len(set(found)) != len(found) or set(found) != set(load_split_ids(split, splits_file)):
            raise ValueError(f"unexpected {split} IDs")
    ids = [e.pmid for e in dev]
    if cfg["demo_sets"] != 3 or set(ids).intersection(e.pmid for e in train):
        raise ValueError("V4 requires three demo sets and separate train/dev splits")
    arms = conditions(train, dev, cfg["demo_sets"])
    scorer = LikelihoodClient(client)
    limit = client.model.config.max_position_embeddings
    summary = {"runs": {}, "versus_A": {}, "files": {}, "context_limit": limit}
    plans = {}
    for arm, demos in arms.items():
        backend = scorer if arm == "B" else client
        requests = [(ex, messages(ex.question, arm, demos)) for ex in dev]
        peak = max(
            len(
                client.tokenizer.apply_chat_template(
                    prompt, tokenize=True, add_generation_prompt=True
                )
            )
            for _, prompt in requests
        )
        reserve = (
            max(map(len, scorer.tokens.values()))
            if arm == "B"
            else client.generation.max_new_tokens
        )
        if peak + reserve > limit:
            raise ValueError(f"context budget exceeded for {arm}")
        settings = {
            **cfg,
            "arm": arm,
            "model": backend.identity,
            "generation": client.generation.to_dict(),
            "max_input_tokens": peak,
            "dev_sha256": ids_checksum(ids),
            "train_sha256": ids_checksum(e.pmid for e in train),
            "demonstrations": [{"pmid": d.pmid, "label": d.label} for d in demos],
            "messages_sha256": config_hash({e.pmid: p for e, p in requests}),
        }
        digest = config_hash(settings)
        prior = out / arm / "dev_run.json"
        if prior.exists() and read_json(prior)["config_hash"] != digest:
            raise ValueError(f"different configuration for {arm}, choose a fresh output folder")
        plans[arm] = (CachedClient(backend, cache, "v4-" + arm), requests, settings, digest)

    predictions = {}
    for arm, (cached, requests, settings, digest) in plans.items():
        folder = out / arm
        preds = predict(cached, arm, requests, digest)
        info = {
            "system": "closed_book",
            "split": "dev",
            "prompt_version": "v4",
            "config": settings,
            "config_hash": digest,
            "cache_hits": cached.hits,
            "cache_misses": cached.misses,
        }
        report = save_run(
            preds, "dev", folder, info, splits_file=splits_file, gold=gold_labels(dev)
        )
        path = folder / "dev_predictions.jsonl"
        if sha256_file(path) != report["predictions_sha256"]:
            raise ValueError("prediction checksum mismatch")
        predictions[arm] = read_predictions(path)
        for file in (path, folder / "dev_metrics.json", folder / "dev_run.json"):
            summary["files"][file.relative_to(out).as_posix()] = sha256_file(file)
        summary["runs"][arm] = {
            k: report[k] for k in ("n", "accuracy", "macro_f1", "per_class", "n_parse_failures")
        }
        if arm != "A":
            changes = compare_runs(predictions["A"], predictions[arm], ids)
            changes.update(
                baseline="A",
                candidate=arm,
                macro_f1_delta_pp=100 * (report["macro_f1"] - summary["runs"]["A"]["macro_f1"]),
            )
            summary["versus_A"][arm] = changes
    summary["D"] = {}
    for metric in ("accuracy", "macro_f1"):
        values = [r[metric] for arm, r in summary["runs"].items() if arm.startswith("D")]
        summary["D"][metric] = {"mean": fmean(values), "std": pstdev(values)}
    write_json(out / "comparison.json", summary)
    return summary
