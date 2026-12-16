"""Versioned prompts. A used version is never edited; changes make a new version."""

from biomedqa.prompts import v1, v2, v3

VERSIONS = {module.PROMPT_VERSION: module for module in (v1, v2, v3)}


def get_prompt(version: str, split: str | None = None):
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}")
    if version in ("v2", "v3") and split not in (None, "dev"):
        raise ValueError(f"exploratory prompt {version} is restricted to dev")
    return VERSIONS[version]
