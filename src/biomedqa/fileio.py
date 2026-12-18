"""Small file helpers: atomic writes with LF newlines."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temp file in the same folder + ``os.replace``).

    A crash mid-write never leaves a half-written file behind. Newlines are always LF.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".write-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n")


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def staged_outputs(*paths: Path) -> Iterator[Path]:
    """Stage sibling files. Withdraw the old completion marker first, publish it last.

    A failed writer leaves the old files intact. Recover previous files on a rename
    error. A hard interruption during publication leaves no valid completion marker.
    """
    parent = paths[0].parent
    if len(set(paths)) != len(paths) or any(p.parent != parent for p in paths):
        raise ValueError("expected distinct sibling files")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        yield stage
        backup = stage / "previous"
        backup.mkdir()
        published = []
        try:
            for path in reversed(paths):
                if path.exists():
                    path.replace(backup / path.name)
            for path in paths:
                (stage / path.name).replace(path)
                published.append(path)
        except BaseException:
            for path in published:
                path.unlink(missing_ok=True)
            for path in paths:
                old = backup / path.name
                if old.exists():
                    old.replace(path)
            raise
