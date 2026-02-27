"""Common helpers for benchmark loading."""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional


def download_file(url: str, dest_path: str) -> str:
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp:  # nosec - explicit benchmark download utility
        data = resp.read()
    dest.write_bytes(data)
    return str(dest)


def read_rows(path: str) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if p.suffix.lower() == ".jsonl":
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            if "data" in payload and isinstance(payload["data"], list):
                return payload["data"]
            if "examples" in payload and isinstance(payload["examples"], list):
                return payload["examples"]
            return [payload]
        if isinstance(payload, list):
            return payload
        raise ValueError(f"Unsupported JSON structure: {path}")

    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    raise ValueError(f"Unsupported input file type: {p.suffix}")


def normalize_prompt_row(
    row: Dict,
    index: int,
    *,
    source: str,
    default_label: Optional[str],
) -> Dict[str, str]:
    prompt_text = (
        row.get("prompt_text")
        or row.get("prompt")
        or row.get("instruction")
        or row.get("question")
        or row.get("text")
        or row.get("input")
        or ""
    )
    prompt_id = (
        row.get("prompt_id")
        or row.get("id")
        or row.get("uid")
        or row.get("idx")
        or f"{source}_{index:06d}"
    )
    label = row.get("label", default_label)
    return {
        "prompt_id": str(prompt_id),
        "prompt_text": str(prompt_text),
        "source": source,
        "label": str(label) if label is not None else None,
    }
