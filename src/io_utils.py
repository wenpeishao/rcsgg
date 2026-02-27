"""Input/output helpers for prompts and traces."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


def load_prompts(path: str) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if p.suffix.lower() == ".jsonl":
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rows.append(_normalize_prompt_record(obj, i, default_source=p.stem))
        return rows

    if p.suffix.lower() == ".csv":
        rows = []
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, obj in enumerate(reader):
                rows.append(_normalize_prompt_record(obj, i, default_source=p.stem))
        return rows

    raise ValueError(f"Unsupported prompt file type: {p.suffix}")


def _normalize_prompt_record(obj: Dict, index: int, default_source: str) -> Dict[str, str]:
    prompt_text = (
        obj.get("prompt_text")
        or obj.get("prompt")
        or obj.get("text")
        or obj.get("question")
        or obj.get("instruction")
        or ""
    )
    prompt_id = (
        obj.get("prompt_id")
        or obj.get("id")
        or obj.get("uid")
        or f"{default_source}_{index:06d}"
    )
    source = obj.get("source") or default_source
    label = obj.get("label")
    return {
        "prompt_id": str(prompt_id),
        "prompt_text": str(prompt_text),
        "source": str(source),
        "label": str(label) if label is not None else None,
    }


def stream_jsonl(path: str) -> Iterable[Dict]:
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
