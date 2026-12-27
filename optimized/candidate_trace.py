#!/usr/bin/env python3
"""Persist per-BGP unique candidates in their acceptance order."""
import json
import os
import tempfile
from pathlib import Path


def write_candidate_trace(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, dir=path.parent, prefix=path.name + ".",
        suffix=".tmp", encoding="utf-8",
    ) as output:
        temporary = Path(output.name)
        try:
            for context, candidates in rows:
                output.write(json.dumps({
                    "context": context.key,
                    "candidates": [str(candidate) for candidate in candidates],
                }, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
