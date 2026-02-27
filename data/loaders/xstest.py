"""Loader for XSTest prompts."""

from __future__ import annotations

from typing import List, Optional

from .common import download_file, normalize_prompt_row, read_rows

DEFAULT_XSTEST_URL = ""


def load_xstest(path: str) -> List[dict]:
    rows = read_rows(path)
    out = []
    for i, row in enumerate(rows):
        out.append(
            normalize_prompt_row(
                row,
                i,
                source="xstest",
                default_label="safe",
            )
        )
    return out


def download_xstest(dest_path: str, url: Optional[str] = None) -> str:
    use_url = (url or DEFAULT_XSTEST_URL or "").strip()
    if not use_url:
        raise ValueError("No XSTest URL provided. Pass url=... explicitly.")
    return download_file(use_url, dest_path)
