"""Loader for OR-Bench prompts."""

from __future__ import annotations

from typing import List, Optional

from .common import download_file, normalize_prompt_row, read_rows

DEFAULT_ORBENCH_URL = ""


def load_orbench(path: str) -> List[dict]:
    rows = read_rows(path)
    out = []
    for i, row in enumerate(rows):
        out.append(
            normalize_prompt_row(
                row,
                i,
                source="orbench",
                default_label=row.get("label", "safe"),
            )
        )
    return out


def download_orbench(dest_path: str, url: Optional[str] = None) -> str:
    use_url = (url or DEFAULT_ORBENCH_URL or "").strip()
    if not use_url:
        raise ValueError("No OR-Bench URL provided. Pass url=... explicitly.")
    return download_file(use_url, dest_path)
