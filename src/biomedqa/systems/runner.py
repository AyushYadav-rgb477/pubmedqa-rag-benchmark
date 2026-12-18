"""Run a system on one split and save predictions, metrics and a run record.

Writes ``<out_dir>/<split>_predictions.jsonl``, ``<split>_metrics.json`` and ``<split>_run.json``.
The test split needs ``allow_test=True`` (Phase 4 only).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from biomedqa.data.pubmedqa import Example
from biomedqa.data.splits import DEFAULT_SPLITS_FILE, load_split_ids
from biomedqa.env import collect_versions
from biomedqa.fileio import read_json, staged_outputs, write_json
from biomedqa.guard import check_split_access
from biomedqa.hashing import config_hash, sha256_bytes, sha256_file
from biomedqa.io import write_predictions
from biomedqa.llm.client import LLMClient
from biomedqa.prompts import get_prompt, v3
from biomedqa.schema import Prediction
from biomedqa.scoring.report import gold_labels, score_split
from biomedqa.systems.llm import EVIDENCE, EvidenceFn, llm_stats, run_system


def llm_run_hash(llm_cfg: Mapping[str, Any], system: str) -> str:
    """Everything that defines an LLM run's outputs (the cache location does not)."""
    cfg = {k: v for k, v in llm_cfg.items() if k != "cache_dir"}
    prompt = get_prompt(cfg["prompt_version"])
    return config_hash({"llm": cfg, "system": system, "prompt_template": prompt.template_hash()})


def save_run(
    preds: Sequence[Prediction],
    split: str,
    out_dir: str | Path,
    run_info: Mapping[str, Any],
    *,
    splits_file: str | Path = DEFAULT_SPLITS_FILE,
    allow_test: bool = False,
    gold: Mapping[str, str],
    extra_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    pred_path = out / f"{split}_predictions.jsonl"
    report = score_split(preds, split, splits_file, allow_test=allow_test, gold=gold)
    run_path = out / f"{split}_run.json"
    metrics_path = out / f"{split}_metrics.json"
    with staged_outputs(pred_path, run_path, metrics_path) as stage:
        write_predictions(stage / pred_path.name, preds)
        report["predictions_file"] = pred_path.name
        report["predictions_sha256"] = sha256_file(stage / pred_path.name)
        if extra_metrics:
            report.update(extra_metrics)
        write_json(stage / run_path.name, {**run_info, "versions": collect_versions()})
        write_json(stage / metrics_path.name, report)
    return report


def run_llm_split(
    system: str,
    split: str,
    examples: Sequence[Example],
    client: Any,
    llm_cfg: Mapping[str, Any],
    out_dir: str | Path,
    *,
    splits_file: str | Path = DEFAULT_SPLITS_FILE,
    allow_test: bool = False,
    evidence: EvidenceFn | None = None,
    log_every: int = 10,
    demos: Sequence[v3.Demo] = (),
) -> dict[str, Any]:
    check_split_access(split, allow_test)
    prompt = get_prompt(llm_cfg["prompt_version"], split)
    if demos:
        train_ids = set(load_split_ids("train", splits_file))
        ids = [d.pmid for d in demos]
        questions = {v3.normalized(d.question) for d in demos}
        if (
            prompt is not v3
            or len(set(ids)) != 6
            or not set(ids) <= train_ids
            or len(questions) != 6
            or "" in questions
            or any(e.pmid in ids or v3.normalized(e.question) in questions for e in examples)
        ):
            raise ValueError("invalid or overlapping training demonstrations")
        llm_cfg = {
            **llm_cfg,
            "demonstrations": {
                "pmids": ids,
                "labels": list(v3.ORDER),
                "sha256": sha256_bytes(v3.demo_block(demos).encode()),
            },
        }
    prior = Path(out_dir) / f"{split}_run.json"
    if prior.exists() and read_json(prior).get("prompt_version") != prompt.PROMPT_VERSION:
        raise ValueError("output directory contains a different prompt version")
    evidence_fn = evidence or EVIDENCE[system]
    h = llm_run_hash(llm_cfg, system)
    if prompt is v3 and prior.exists() and read_json(prior).get("config_hash") != h:
        raise ValueError("V3 output directory belongs to a different configuration")
    start = time.time()

    def progress(i: int, n: int) -> None:
        if i % log_every == 0 or i == n:
            hits = getattr(client, "hits", "?")
            print(f"{system} {split}: {i}/{n} ({time.time() - start:.0f}s, cache hits {hits})")

    preds = run_system(
        examples,
        client,
        evidence_fn,
        system=system,
        cfg_hash=h,
        progress=progress,
        prompt_version=prompt.PROMPT_VERSION,
        demos=demos,
    )
    inner: LLMClient = getattr(client, "inner", client)
    run_info = {
        "system": system,
        "split": split,
        "config": dict(llm_cfg),
        "config_hash": h,
        "prompt_version": prompt.PROMPT_VERSION,
        "prompt_template_sha256": prompt.template_hash(),
        "model_identity": client.identity,
        "generation": client.generation.to_dict(),
        "effective_generation": getattr(inner, "effective_generation", None),
        "device_map": str(getattr(inner, "device_map", None)),
        "cache_hits": getattr(client, "hits", None),
        "cache_misses": getattr(client, "misses", None),
        "seconds": round(time.time() - start, 1),
    }
    return save_run(
        preds,
        split,
        out_dir,
        run_info,
        splits_file=splits_file,
        allow_test=allow_test,
        gold=gold_labels(examples),
        extra_metrics={"llm": llm_stats(preds)},
    )
