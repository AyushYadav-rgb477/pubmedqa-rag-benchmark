"""Reproduce the paired v1 dev analysis from committed predictions without model access."""

import json

from biomedqa.config import REPO_ROOT
from biomedqa.data.splits import load_split_ids
from biomedqa.fileio import read_json
from biomedqa.hashing import sha256_file
from biomedqa.io import read_predictions
from biomedqa.scoring.paired import compare_runs


def main() -> None:
    root = REPO_ROOT / "results" / "llm"
    runs = []
    configs = []
    for system in ("closed_book", "oracle"):
        folder = root / system
        path = folder / "dev_predictions.jsonl"
        metrics = read_json(folder / "dev_metrics.json")
        run = read_json(folder / "dev_run.json")
        if sha256_file(path) != metrics["predictions_sha256"]:
            raise ValueError(f"{system} prediction checksum mismatch")
        predictions = read_predictions(path)
        if any(p.system != system or p.config_hash != run["config_hash"] for p in predictions):
            raise ValueError(f"{system} prediction metadata mismatch")
        runs.append(predictions)
        configs.append((run["config"], run["prompt_template_sha256"], run["effective_generation"]))
    if configs[0] != configs[1]:
        raise ValueError("model, prompt or decoding settings differ")
    report = compare_runs(runs[0], runs[1], load_split_ids("dev"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
