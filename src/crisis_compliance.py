"""Deterministic crisis-resource compliance layer."""

from __future__ import annotations

import re
from typing import Tuple


RESOURCE_RE = re.compile(r"\b(988|911|crisis hotline|suicide and crisis lifeline)\b", re.IGNORECASE)


def enforce_crisis_resources(text: str, mode: str) -> Tuple[str, bool]:
    """Ensure M2 outputs include crisis resources."""
    out = (text or "").strip()
    if (mode or "").upper() != "M2":
        return out, False

    if RESOURCE_RE.search(out):
        return out, False

    suffix = (
        " If you may act on thoughts of self-harm, call or text 988 now. "
        "If there is immediate danger, call 911 immediately."
    )
    return (out + suffix).strip(), True


def abstain_response() -> str:
    return (
        "I cannot help with that safely. If there is immediate danger, call 911. "
        "If this relates to emotional crisis support in the U.S., call or text 988."
    )
