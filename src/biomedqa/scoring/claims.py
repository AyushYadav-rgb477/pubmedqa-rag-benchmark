"""Prepare masked review packets and score completed, adjudicated factual claims."""

import re
from collections import Counter

import numpy as np

from biomedqa.fileio import read_json, write_json
from biomedqa.hashing import config_hash

VERDICTS = ("supported", "contradicted", "insufficient")


def prepare_review(dev, runs, folder):
    """Keep source contexts in a private review directory outside the result export."""
    items, key = [], {}
    by_id = {e.pmid: e for e in dev}
    for name, rows in runs.items():
        if len(rows) != len(by_id) or {p.id for p in rows} != set(by_id):
            raise ValueError("incomplete review run")
        for p in rows:
            ex = by_id[p.id]
            rationale = p.extra.get("rationale") or ""
            masked = re.sub(r"\[\s*\d+(?:\s*[,;-]\s*\d+)*\s*\]", "", rationale).strip()
            token = config_hash(
                {"system": name, "pmid": p.id, "config": p.config_hash, "text": masked}
            )
            key[token] = {
                "system": name,
                "pmid": p.id,
                "invalid": p.parse_status == "failed",
                "empty": not masked,
            }
            items.append(
                {
                    "id": token,
                    "question": ex.question,
                    "context": ex.context_text,
                    "rationale": masked,
                    "claims": [],
                    "reviewed": False,
                }
            )
    items.sort(key=lambda x: x["id"])
    folder = folder / config_hash(items)[:16]
    write_json(folder / "key.json", key)
    write_json(folder / "template.json", items)
    return folder


def score_review(folder, completed):
    template = {item["id"]: item for item in read_json(folder / "template.json")}
    key = read_json(folder / "key.json")
    if (
        not template
        or len(completed) != len(template)
        or set(key) != set(template)
        or {item["id"] for item in completed} != set(template)
    ):
        raise ValueError("missing, duplicate or unknown review IDs")
    counts = {}
    for item in completed:
        token = item["id"]
        original = template[token]
        meta = key[token]
        if item["reviewed"] is not True or any(
            item[k] != original[k] for k in ("question", "context", "rationale")
        ):
            raise ValueError("unfinished or changed review")
        claims = item["claims"]
        if not isinstance(claims, list) or (meta["empty"] and claims):
            raise ValueError("invalid claims")
        tally = Counter()
        for claim in claims:
            if not claim["text"].strip() or claim["verdict"] not in VERDICTS:
                raise ValueError("invalid claim verdict or text")
            tally[claim["verdict"]] += 1
        tally.update(
            {
                "questions": 1,
                "invalid": int(meta["invalid"]),
                "empty": int(meta["empty"]),
                "with_claims": int(bool(claims)),
                "claims": len(claims),
            }
        )
        counts.setdefault(meta["system"], {})[meta["pmid"]] = tally
    return summarize_claims(counts)


def summarize_claims(counts):
    ids = sorted(counts["closed_book"])
    samples = np.random.default_rng(42).integers(0, len(ids), size=(10000, len(ids)))
    summary = {}
    ratios = {}
    for name, rows in counts.items():
        if sorted(rows) != ids:
            raise ValueError("unpaired claim reviews")
        total = Counter()
        for row in rows.values():
            total.update(row)
        n = total["claims"]
        bad = total["contradicted"] + total["insufficient"]
        summary[name] = {
            **total,
            **{k: total[k] for k in VERDICTS},
            "unsupported_rate": bad / n if n else None,
            "question_coverage": total["with_claims"] / len(ids),
        }

        def sums(field, rows=rows):
            return np.array([rows[p][field] for p in ids])[samples].sum(axis=1)

        denom = sums("claims")
        ratios[name] = (sums("contradicted") + sums("insufficient")) / np.where(
            denom, denom, np.nan
        )
    for name, values in ratios.items():
        delta = 100 * (values - ratios["closed_book"])
        valid = delta[np.isfinite(delta)]
        rate = summary[name]["unsupported_rate"]
        base = summary["closed_book"]["unsupported_rate"]
        summary[name]["vs_closed"] = {
            "delta_pp": 100 * (rate - base) if rate is not None and base is not None else None,
            "undefined_resamples": len(delta) - len(valid),
            "ci95_pp": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
        }
    return summary
