"""JSONL trace writer and resume helpers."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, Set


class TraceLogger:
    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: Dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.output_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def processed_ids(self) -> Set[str]:
        ids: Set[str] = set()
        if not self.output_path.exists():
            return ids
        with self.output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    pid = str(obj.get("prompt_id", "")).strip()
                    if pid:
                        ids.add(pid)
                except json.JSONDecodeError:
                    continue
        return ids
