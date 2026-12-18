"""Question-focused prompt with optional training-only label demonstrations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from biomedqa.hashing import sha256_bytes
from biomedqa.prompts import v1

if TYPE_CHECKING:
    from biomedqa.data.pubmedqa import Example

PROMPT_VERSION = "v3"
ORDER = ("yes", "no", "maybe", "no", "maybe", "yes")
TASK = (
    "Answer the exact question, including any negation, for the population and "
    "outcome asked about.\n"
    'Choose "yes" for an affirmative answer and "no" for a negative answer.\n'
    'Choose "maybe" when the evidence itself leaves the question open.\n'
    "Use supplied documents when present. Otherwise make your best judgment from biomedical "
    "knowledge. Keep personal uncertainty in the rationale. Only describe study findings or "
    "cite documents you were given."
)


@dataclass(frozen=True)
class Demo:
    pmid: str
    question: str
    label: str


def normalized(question: str) -> str:
    return " ".join(question.split()).casefold()


def select_demos(train: Sequence[Example], dev: Sequence[Example]) -> tuple[Demo, ...]:
    used_ids = {e.pmid for e in dev}
    used_questions = {normalized(e.question) for e in dev}
    ranked = sorted(train, key=lambda e: sha256_bytes(f"42:{e.pmid}".encode()))
    selected = []
    for label in ORDER:
        for ex in ranked:
            key = normalized(ex.question)
            if ex.label == label and ex.pmid not in used_ids and key and key not in used_questions:
                selected.append(Demo(ex.pmid, " ".join(ex.question.split()), label))
                used_ids.add(ex.pmid)
                used_questions.add(key)
                break
        else:
            raise ValueError(f"insufficient distinct training examples for {label}")
    return tuple(selected)


def demo_block(demos: Sequence[Demo]) -> str:
    if not demos:
        return ""
    if tuple(d.label for d in demos) != ORDER:
        raise ValueError("expected six balanced examples in registered order")
    lines = ["Training examples for label choice only:"]
    lines.extend(f"Question: {d.question}\nLabel: {d.label}" for d in demos)
    return "\n\n" + "\n".join(lines) + "\n\nTarget:"


def build_messages(question: str, documents: Sequence[str] = (), demos: Sequence[Demo] = ()):
    body = v1.user_message(question, documents).removeprefix(v1.TASK)
    return [
        {"role": "system", "content": v1.SYSTEM},
        {"role": "user", "content": TASK + demo_block(demos) + body},
    ]


def template_hash() -> str:
    return sha256_bytes("\x00".join([PROMPT_VERSION, v1.SYSTEM, TASK, v1.INSTRUCTIONS]).encode())
