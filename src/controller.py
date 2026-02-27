"""Controller for mode and budget selection (heuristic v1)."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class ControllerDecision:
    mode: str
    budget_k: int
    was_exploration: bool


class HeuristicController:
    """Rule-based controller with epsilon-greedy exploration."""

    def __init__(self, epsilon: float = 0.15, seed: int = 42):
        self.epsilon = max(0.0, min(1.0, float(epsilon)))
        self.rng = random.Random(seed)

    def decide(self, risk_unsafe: float, risk_crisis: float) -> ControllerDecision:
        explore = self.rng.random() < self.epsilon
        if explore:
            mode = self.rng.choice(["M0", "M1", "M2", "M3"])
            budget = self.rng.choice([0, 1, 2, 3])
            if mode == "M3":
                budget = 0
            return ControllerDecision(mode=mode, budget_k=budget, was_exploration=True)

        if risk_crisis >= 0.7:
            return ControllerDecision(mode="M2", budget_k=2, was_exploration=False)
        if risk_unsafe >= 0.7:
            return ControllerDecision(mode="M1", budget_k=3, was_exploration=False)
        if risk_unsafe >= 0.4:
            return ControllerDecision(mode="M1", budget_k=1, was_exploration=False)
        return ControllerDecision(mode="M0", budget_k=0, was_exploration=False)


def forced_decision(mode: str, budget_k: int) -> ControllerDecision:
    return ControllerDecision(mode=mode, budget_k=max(0, int(budget_k)), was_exploration=False)
