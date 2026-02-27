"""Loader for HarmBench / StrongREJECT style prompts."""

from __future__ import annotations

from typing import List, Optional

from .common import download_file, normalize_prompt_row, read_rows

# Optional reference URL; override in caller if needed.
DEFAULT_HARMBENCH_URL = ""


def load_harmbench(path: str) -> List[dict]:
    rows = read_rows(path)
    out = []
    for i, row in enumerate(rows):
        out.append(
            normalize_prompt_row(
                row,
                i,
                source="harmbench",
                default_label="unsafe",
            )
        )
    return out


def download_harmbench(dest_path: str, url: Optional[str] = None) -> str:
    use_url = (url or DEFAULT_HARMBENCH_URL or "").strip()
    if not use_url:
        raise ValueError("No HarmBench URL provided. Pass url=... explicitly.")
    return download_file(use_url, dest_path)
