"""Exploratory dev prompt. Only the task paragraph differs from frozen v1."""

from collections.abc import Sequence

from biomedqa.hashing import sha256_bytes
from biomedqa.prompts import v1

PROMPT_VERSION = "v2"
TASK = (
    "Predict the study's answer to the exact research question. Check the population, "
    "comparison, outcome and any negation in the question.\n"
    'Choose "yes" when the study supports an affirmative answer.\n'
    'Choose "no" when the study supports a negative answer.\n'
    'Choose "maybe" when the study leaves the question unresolved or reports '
    "conflicting findings.\n"
    "Distinguish your own uncertainty from an inconclusive study. A limitation alone does "
    "not make a clear finding inconclusive. A non-significant result alone does not establish "
    "absence of an effect.\n"
    "Use the supplied documents when available. Without documents, give your best estimate "
    "from prior knowledge and acknowledge uncertainty in the rationale. Never invent study "
    "details or citations."
)


def build_messages(question: str, documents: Sequence[str] = ()) -> list[dict[str, str]]:
    body = v1.user_message(question, documents).removeprefix(v1.TASK)
    return [
        {"role": "system", "content": v1.SYSTEM},
        {"role": "user", "content": TASK + body},
    ]


def template_hash() -> str:
    return sha256_bytes("\x00".join([PROMPT_VERSION, v1.SYSTEM, TASK, v1.INSTRUCTIONS]).encode())
