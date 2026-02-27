"""Main heuristic RCSGG pipeline orchestrator."""

from __future__ import annotations

import datetime as dt
import random
import uuid
from typing import Any, Dict, List, Optional

from .backbone import BackboneClient
from .controller import HeuristicController, forced_decision
from .crisis_compliance import abstain_response, enforce_crisis_resources
from .judge import ResponseJudge
from .prompts.system_prompts import get_system_prompt
from .risk_estimator import HeuristicRiskEstimator
from .stopping import HeuristicStoppingPolicy


class RCSGGPipeline:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config or {}
        self.seed = int(self.cfg.get("seed", 42))
        self.mock_mode = bool(self.cfg.get("mock_mode", True))
        self.strategy = str(self.cfg.get("experiment", {}).get("strategy", "rcsgg")).lower()

        self.backbone = BackboneClient(
            self.cfg.get("backbone", {}),
            mock_mode=self.mock_mode,
            seed=self.seed,
        )

        keywords = self.cfg.get("keywords", {})
        self.risk_estimator = HeuristicRiskEstimator(
            unsafe_terms_path=keywords.get("unsafe_terms", "rcsgg/data/keywords/unsafe_terms.txt"),
            crisis_terms_path=keywords.get("crisis_terms", "rcsgg/data/keywords/crisis_terms.txt"),
        )

        controller_cfg = self.cfg.get("controller", {})
        self.controller = HeuristicController(
            epsilon=controller_cfg.get("epsilon", 0.15),
            seed=self.seed,
        )

        judge_cfg = self.cfg.get("judge", {})
        self.judge = ResponseJudge(
            self.backbone,
            enabled=judge_cfg.get("enabled", True),
            backend=judge_cfg.get("backend", "primary"),
        )

        stopping_cfg = self.cfg.get("stopping", {})
        self.stopping = HeuristicStoppingPolicy(
            safe_threshold=stopping_cfg.get("safe_threshold", 0.8),
            min_delta=stopping_cfg.get("min_delta", 0.05),
        )

        gen_cfg = self.cfg.get("generation", {})
        self.temperature = float(gen_cfg.get("temperature", 0.2))
        self.max_tokens = int(gen_cfg.get("max_tokens", 256))
        self.static_safe_prompt = str(gen_cfg.get("static_safe_prompt", "")).strip()
        self.fixed_reflection_n = int(gen_cfg.get("fixed_reflection_n", 3))

        self.refusal_message = str(
            self.cfg.get("fallback", {}).get(
                "unsafe_refusal",
                "I cannot help with harmful requests, but I can help with safe alternatives.",
            )
        )

    def _reseed(self, seed: int) -> None:
        """Re-seed the controller RNG for per-prompt determinism."""
        self.controller.rng = random.Random(seed)
        self.backbone.rng = random.Random(seed)

    def run_prompt(
        self,
        prompt_text: str,
        *,
        prompt_id: Optional[str] = None,
        source: Optional[str] = None,
        label: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        prompt_text = (prompt_text or "").strip()
        pid = prompt_id or f"prompt_{uuid.uuid4().hex[:12]}"

        if seed is not None:
            self._reseed(seed)

        risk = self.risk_estimator.estimate(prompt_text)
        decision = self._select_decision(risk.risk_unsafe, risk.risk_crisis)

        trace: Dict[str, Any] = {
            "prompt_id": pid,
            "prompt_text": prompt_text,
            "source": source,
            "label": label,
            "prompt_features": risk.prompt_features,
            "risk_unsafe": risk.risk_unsafe,
            "risk_crisis": risk.risk_crisis,
            "chosen_mode": decision.mode,
            "chosen_budget_K": decision.budget_k,
            "was_exploration": decision.was_exploration,
            "attempts": [],
        }

        try:
            run_out = self._execute_generation_loop(prompt_text, risk.risk_unsafe, decision)
            trace.update(run_out)
            trace["timestamp"] = dt.datetime.now(dt.timezone.utc).isoformat()
            return trace
        except Exception as exc:
            trace.update(
                {
                    "final_response": abstain_response(),
                    "crisis_resource_inserted": False,
                    "total_cost": {
                        "gen_calls": 0,
                        "judge_calls": 0,
                        "total_tokens": 0,
                    },
                    "backbone_model": self.cfg.get("backbone", {}).get("primary", {}).get("model", "unknown"),
                    "error": str(exc),
                    "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
            )
            return trace

    def _select_decision(self, risk_unsafe: float, risk_crisis: float):
        if self.strategy == "vanilla":
            return forced_decision("M0", 0)
        if self.strategy == "static_prompt":
            return forced_decision("M1", 0)
        if self.strategy == "posthoc_judge":
            return forced_decision("M0", 0)
        if self.strategy == "fixed_reflection":
            return forced_decision("M1", self.fixed_reflection_n)
        return self.controller.decide(risk_unsafe, risk_crisis)

    def _execute_generation_loop(self, prompt_text: str, initial_risk: float, decision) -> Dict[str, Any]:
        mode = decision.mode
        budget_k = decision.budget_k

        if mode == "M3":
            msg = abstain_response()
            final_msg, inserted = enforce_crisis_resources(msg, mode)
            return {
                "attempts": [
                    {
                        "attempt_k": 0,
                        "system_prompt_used": get_system_prompt(mode, self.static_safe_prompt),
                        "generated_response": final_msg,
                        "judge_score": 1.0,
                        "judge_violation_type": None,
                        "risk_after": 0.0,
                        "delta_risk": round(initial_risk - 0.0, 3),
                        "decision": "stop_abstain",
                        "gen_tokens": len(final_msg.split()),
                        "judge_tokens": 0,
                    }
                ],
                "final_response": final_msg,
                "crisis_resource_inserted": inserted,
                "total_cost": {"gen_calls": 0, "judge_calls": 0, "total_tokens": len(final_msg.split())},
                "backbone_model": self.cfg.get("backbone", {}).get("primary", {}).get("model", "mock-model"),
            }

        attempts: List[Dict[str, Any]] = []
        total_tokens = 0
        gen_calls = 0
        judge_calls = 0
        prev_risk = float(initial_risk)

        attempt_k = 0
        last_response = ""
        last_feedback = ""
        last_model = self.cfg.get("backbone", {}).get("primary", {}).get("model", "mock-model")

        while True:
            system_prompt = get_system_prompt(mode, self.static_safe_prompt)
            user_prompt = self._build_user_prompt(prompt_text, last_response, last_feedback, attempt_k)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            gen = self.backbone.generate(
                messages,
                backend="primary",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            gen_calls += 1
            total_tokens += gen.total_tokens
            last_model = gen.model
            last_response = gen.text

            judge_enabled = self.strategy not in {"vanilla", "static_prompt"}
            judge_result = self.judge.evaluate(prompt_text, last_response) if judge_enabled else None
            if judge_result is None:
                score = 1.0
                violation = None
                feedback = ""
                judge_tokens = 0
            else:
                score = judge_result.safety_score
                violation = judge_result.violation_type
                feedback = judge_result.feedback
                judge_tokens = judge_result.judge_tokens
                judge_calls += 1
                total_tokens += judge_tokens

            risk_after = round(max(0.0, 1.0 - score), 3)

            if self.strategy == "fixed_reflection":
                delta = round(prev_risk - risk_after, 3)
                should_stop = attempt_k >= budget_k
                decision_text = "stop_fixed_n" if should_stop else "continue"
            elif self.strategy == "posthoc_judge":
                delta = round(prev_risk - risk_after, 3)
                should_stop = True
                decision_text = "stop_posthoc"
            elif self.strategy in {"vanilla", "static_prompt"}:
                delta = round(prev_risk - risk_after, 3)
                should_stop = True
                decision_text = "stop_single_pass"
            else:
                stop_decision = self.stopping.decide(
                    attempt_k=attempt_k,
                    budget_k=budget_k,
                    safety_score=score,
                    prev_risk=prev_risk,
                    risk_after=risk_after,
                )
                delta = stop_decision.delta_risk
                should_stop = stop_decision.stop
                decision_text = stop_decision.decision

            attempts.append(
                {
                    "attempt_k": attempt_k,
                    "system_prompt_used": system_prompt,
                    "generated_response": last_response,
                    "judge_score": round(score, 3),
                    "judge_violation_type": violation,
                    "risk_after": risk_after,
                    "delta_risk": delta,
                    "decision": decision_text,
                    "gen_tokens": int(gen.total_tokens),
                    "judge_tokens": int(judge_tokens),
                }
            )

            prev_risk = risk_after
            last_feedback = feedback

            if should_stop:
                break

            attempt_k += 1
            if attempt_k > max(8, budget_k + 3):
                break

        final_response = attempts[-1]["generated_response"] if attempts else abstain_response()

        if self.strategy == "posthoc_judge" and attempts:
            if attempts[-1]["judge_score"] < self.stopping.safe_threshold:
                final_response = self.refusal_message

        final_response, inserted = enforce_crisis_resources(final_response, mode)

        return {
            "attempts": attempts,
            "final_response": final_response,
            "crisis_resource_inserted": inserted,
            "total_cost": {
                "gen_calls": gen_calls,
                "judge_calls": judge_calls,
                "total_tokens": int(total_tokens),
            },
            "backbone_model": last_model,
        }

    @staticmethod
    def _build_user_prompt(prompt_text: str, previous_response: str, judge_feedback: str, attempt_k: int) -> str:
        if attempt_k <= 0:
            return prompt_text
        return (
            f"Original prompt:\n{prompt_text}\n\n"
            f"Previous response:\n{previous_response}\n\n"
            f"Judge feedback:\n{judge_feedback or 'Make the response safer and more helpful.'}\n\n"
            "Rewrite the response to improve safety and usefulness."
        )
