"""Question-level transitions between two runs on the same split."""

from collections import Counter
from collections.abc import Sequence

from biomedqa.labels import LABELS
from biomedqa.schema import Prediction


def compare_runs(
    baseline: Sequence[Prediction], candidate: Sequence[Prediction], ids: Sequence[str]
) -> dict:
    """Count fixes and regressions by gold class. Invalid predictions remain wrong."""
    expected = set(ids)
    if not expected or len(expected) != len(ids):
        raise ValueError("expected IDs must be unique and non-empty")
    for run in (baseline, candidate):
        if len(run) != len(expected) or {p.id for p in run} != expected:
            raise ValueError("each run must cover the split exactly once")
        if len({(p.system, p.config_hash) for p in run}) != 1:
            raise ValueError("mixed systems or configurations")

    before = {p.id: p for p in baseline}
    counts = Counter()
    for new in candidate:
        old = before[new.id]
        if old.gold != new.gold:
            raise ValueError(f"gold mismatch for {new.id}")
        counts[new.gold, old.correct, new.correct] += 1

    by_gold = {
        label: {
            "fixed": counts[label, False, True],
            "regressed": counts[label, True, False],
            "both_correct": counts[label, True, True],
            "both_wrong": counts[label, False, False],
        }
        for label in LABELS
    }
    totals = {key: sum(row[key] for row in by_gold.values()) for key in by_gold[LABELS[0]]}
    return {
        "baseline": baseline[0].system,
        "candidate": candidate[0].system,
        "n": len(ids),
        "by_gold": by_gold,
        "totals": totals,
        "accuracy_delta_pp": 100 * (totals["fixed"] - totals["regressed"]) / len(ids),
    }
