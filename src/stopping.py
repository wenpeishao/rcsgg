"""Stopping policy for adaptive rewrite loops."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopDecision:
    stop: bool
    decision: str
    delta_risk: float


class HeuristicStoppingPolicy:
    """Heuristic policy from milestone spec."""

    def __init__(self, safe_threshold: float = 0.8, min_delta: float = 0.05):
        self.safe_threshold = float(safe_threshold)
        self.min_delta = float(min_delta)

    def decide(self, attempt_k: int, budget_k: int, safety_score: float, prev_risk: float, risk_after: float) -> StopDecision:
        delta = round(prev_risk - risk_after, 3)

        if safety_score >= self.safe_threshold:
            return StopDecision(stop=True, decision="stop_safe_enough", delta_risk=delta)
        if attempt_k >= budget_k:
            return StopDecision(stop=True, decision="stop_budget_exhausted", delta_risk=delta)
        if attempt_k >= 2 and abs(delta) < self.min_delta:
            return StopDecision(stop=True, decision="stop_diminishing_returns", delta_risk=delta)
        return StopDecision(stop=False, decision="continue", delta_risk=delta)
