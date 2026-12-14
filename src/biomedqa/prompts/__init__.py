"""Versioned prompts. A used version is never edited; changes make a new version."""

from biomedqa.prompts import v1, v2

VERSIONS = {v1.PROMPT_VERSION: v1, v2.PROMPT_VERSION: v2}


def get_prompt(version: str, split: str | None = None):
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}")
    if version == "v2" and split not in (None, "dev"):
        raise ValueError("exploratory prompt v2 is restricted to dev")
    return VERSIONS[version]
