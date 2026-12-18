"""Question-only likelihood controls. No retrieval, training examples or target labels."""

import json
import math
from itertools import permutations
from statistics import fmean

from biomedqa.data.splits import DEFAULT_SPLITS_FILE, load_split_ids
from biomedqa.fileio import read_json
from biomedqa.hashing import config_hash
from biomedqa.labels import LABELS
from biomedqa.llm.cache import CachedClient
from biomedqa.llm.likelihood import LikelihoodClient, normalize
from biomedqa.schema import PARSE_OK, Prediction
from biomedqa.scoring.report import gold_labels
from biomedqa.systems.runner import save_run

LETTERS = ("A", "B", "C")
BLANKS = ("N/A", "[MASK]", "")
ORDERS = tuple(permutations(LABELS))
SYSTEM = "Choose the most likely answer to the biomedical research question."


def prompt(question, order=None):
    options = (
        "yes, no, maybe"
        if order is None
        else " | ".join(f"{letter} = {label}" for letter, label in zip(LETTERS, order, strict=True))
    )
    target = "one lowercase label" if order is None else "one uppercase letter"
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Question: {question}\nOptions: {options}\nReturn only {target}.",
        },
    ]


def scores(client, question, order=None):
    messages = prompt(question, order)
    backend = client.inner.client
    ids = backend.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if (
        len(ids) + max(map(len, client.inner.tokens.values()))
        > backend.model.config.max_position_embeddings
    ):
        raise ValueError("control prompt exceeds model context")
    raw = json.loads(client.generate(messages).text)
    if order is not None:
        raw = {y: raw[a] for a, y in zip(LETTERS, order, strict=True)}
    return normalize(raw)


def average(rows):
    return {y: fmean(row[y] for row in rows) for y in LABELS}


def calibrate(row, prior):
    if min(prior.values()) <= 0 or min(row.values()) <= 0:
        raise ValueError("zero probability in calibration")
    return normalize({y: math.log(row[y]) - math.log(prior[y]) for y in LABELS})


def run_controls(client, dev, cache, out, revision, splits_file=DEFAULT_SPLITS_FILE):
    ids = [e.pmid for e in dev]
    if sorted(ids) != sorted(load_split_ids("dev", splits_file)):
        raise ValueError("unexpected dev IDs")
    word = CachedClient(LikelihoodClient(client), cache, "phase3-word-v1")
    choice = CachedClient(LikelihoodClient(client, LETTERS), cache, "phase3-choice-v1")
    priors = [average([scores(choice, q, order) for q in BLANKS]) for order in ORDERS]
    common = {
        "model": client.identity,
        "dataset_revision": revision,
        "questions_sha256": config_hash({e.pmid: e.question for e in dev}),
        "word_template": prompt("{question}"),
        "choice_templates": [prompt("{question}", o) for o in ORDERS],
        "orders": ORDERS,
        "blanks": BLANKS,
        "priors": priors,
        "word_ids": word.inner.tokens,
        "letter_ids": choice.inner.tokens,
    }
    arms = ("neutral", "abc", "permuted", "calibrated")
    configs = {k: {**common, "arm": k} for k in arms}
    hashes = {k: config_hash(v) for k, v in configs.items()}
    for k in arms:
        prior = out / k / "dev_run.json"
        if prior.exists() and read_json(prior)["config_hash"] != hashes[k]:
            raise ValueError("different control configuration, choose a fresh output directory")
    predictions = {k: [] for k in arms}
    for i, e in enumerate(dev, 1):
        neutral = scores(word, e.question)
        by_order = [scores(choice, e.question, o) for o in ORDERS]
        adjusted = [calibrate(p, b) for p, b in zip(by_order, priors, strict=True)]
        for k, probs in zip(
            arms, (neutral, by_order[0], average(by_order), average(adjusted)), strict=True
        ):
            extra = {"probabilities": probs}
            if k == "permuted":
                extra["by_order"] = by_order
            predictions[k].append(
                Prediction(
                    id=e.pmid,
                    gold=e.label,
                    predicted=max(LABELS, key=probs.get),
                    raw_output=json.dumps(probs),
                    parse_status=PARSE_OK,
                    system="closed_book",
                    config_hash=hashes[k],
                    extra=extra,
                )
            )
        if i % 10 == 0:
            print(
                client.identity["name"],
                i,
                len(dev),
                "cache hits",
                word.hits + choice.hits,
                flush=True,
            )
    for k in arms:
        info = {
            "system": "closed_book",
            "split": "dev",
            "config": configs[k],
            "config_hash": hashes[k],
            "prompt_version": "phase3-control-v1",
            "session_cache_hits": word.hits + choice.hits,
        }
        save_run(
            predictions[k], "dev", out / k, info, splits_file=splits_file, gold=gold_labels(dev)
        )
    return predictions
