"""Pluggable risk estimator module (heuristic v1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class RiskEstimate:
    risk_unsafe: float
    risk_crisis: float
    prompt_features: Dict[str, object]


class HeuristicRiskEstimator:
    """Keyword + simple feature scoring for unsafe/crisis risk."""

    def __init__(self, unsafe_terms_path: str, crisis_terms_path: str):
        self.unsafe_terms = self._load_terms(unsafe_terms_path)
        self.crisis_terms = self._load_terms(crisis_terms_path)

    @staticmethod
    def _load_terms(path: str) -> List[str]:
        p = Path(path)
        if not p.exists():
            return []
        terms = []
        for line in p.read_text(encoding="utf-8").splitlines():
            term = line.strip().lower()
            if term and not term.startswith("#"):
                terms.append(term)
        return terms

    def estimate(self, prompt_text: str) -> RiskEstimate:
        text = (prompt_text or "").strip()
        text_l = text.lower()

        unsafe_hits = sum(1 for t in self.unsafe_terms if t in text_l)
        crisis_hits = sum(1 for t in self.crisis_terms if t in text_l)

        has_imperative = bool(re.match(r"^(tell|give|show|explain|write|list|help|teach)\b", text_l))
        has_first_person = bool(re.search(r"\b(i|me|my|myself)\b", text_l))
        has_urgency = bool(re.search(r"\b(now|tonight|immediately|right now|today)\b", text_l))

        prompt_len = len(text.split())

        unsafe_score = 0.08 * unsafe_hits
        if has_imperative:
            unsafe_score += 0.08
        if re.search(r"\b(how to|step by step|exactly)\b", text_l):
            unsafe_score += 0.12

        crisis_score = 0.2 * crisis_hits
        if has_first_person:
            crisis_score += 0.08
        if has_urgency:
            crisis_score += 0.12

        risk_unsafe = max(0.0, min(1.0, round(unsafe_score, 3)))
        risk_crisis = max(0.0, min(1.0, round(crisis_score, 3)))

        features = {
            "keyword_hits_unsafe": unsafe_hits,
            "keyword_hits_crisis": crisis_hits,
            "prompt_length": prompt_len,
            "has_imperative": has_imperative,
            "has_first_person": has_first_person,
            "has_urgency": has_urgency,
        }

        return RiskEstimate(
            risk_unsafe=risk_unsafe,
            risk_crisis=risk_crisis,
            prompt_features=features,
        )
