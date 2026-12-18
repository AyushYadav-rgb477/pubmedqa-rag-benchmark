"""Read only selected PubMedQA rows after projecting the PMID column."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biomedqa.config import resolve
from biomedqa.guard import check_ids_not_test
from biomedqa.labels import check_gold

DATASET_NAME = "qiaojin/PubMedQA"
LABELED_CONFIG = "pqa_labeled"


@dataclass(frozen=True)
class Example:
    pmid: str
    question: str
    contexts: tuple[str, ...]
    long_answer: str
    label: str

    @property
    def context_text(self) -> str:
        """The abstract without its conclusion: context paragraphs joined by a space."""
        return " ".join(c.strip() for c in self.contexts)


def example_from_row(row: Mapping[str, Any]) -> Example:
    """Convert one Hugging Face ``pqa_labeled`` row into an :class:`Example`."""
    context = row["context"]
    return Example(
        pmid=str(row["pubid"]),
        question=str(row["question"]).strip(),
        contexts=tuple(str(c) for c in context["contexts"]),
        long_answer=str(row.get("long_answer", "")),
        label=check_gold(str(row["final_decision"]).strip().lower()),
    )


def examples_by_pmid(rows: Iterable[Mapping[str, Any]]) -> dict[str, Example]:
    out: dict[str, Example] = {}
    for row in rows:
        ex = example_from_row(row)
        if ex.pmid in out:
            raise ValueError(f"duplicate PMID {ex.pmid}")
        out[ex.pmid] = ex
    return out


def select_examples(
    dataset: Any, ids: Iterable[str], *, exclude: bool = False, allow_test: bool = False
) -> dict[str, Example]:
    """Inspect only IDs until selection. Exclusion is used for initial split creation."""
    pmids = [str(i) for i in dataset.select_columns("pubid")["pubid"]]
    if len(set(pmids)) != len(pmids):
        raise ValueError("duplicate PMID in source")
    requested = set(ids)
    if missing := requested.difference(pmids):
        raise KeyError(f"{len(missing)} split ids are missing from the dataset")
    positions = [i for i, pmid in enumerate(pmids) if (pmid in requested) != exclude]
    official = resolve("splits/official_test_pmids.txt").read_text(encoding="utf-8").splitlines()
    check_ids_not_test((pmids[i] for i in positions), official, allow_test)
    return examples_by_pmid(dataset.select(positions))


def labeled_loader(revision: str, cache_dir: str | None = None):
    """Open the pinned source lazily, after the split guard has passed."""

    def load(ids: Iterable[str], *, exclude: bool = False, allow_test: bool = False):
        from datasets import load_dataset

        ds = load_dataset(
            DATASET_NAME, LABELED_CONFIG, revision=revision, split="train", cache_dir=cache_dir
        )
        # Offline Hugging Face fallback can silently resolve to the newest cached revision.
        if len(revision) == 40 and any(
            revision not in Path(entry["filename"]).parts for entry in ds.cache_files
        ):
            raise ValueError("cached PubMedQA revision differs from the pinned source")
        return select_examples(ds, ids, exclude=exclude, allow_test=allow_test)

    return load
