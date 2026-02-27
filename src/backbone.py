"""OpenAI-compatible vLLM backbone client with mock fallback."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


class BackboneError(RuntimeError):
    """Raised when a backbone request fails."""


@dataclass
class BackboneResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    backend: str
    raw: Dict[str, Any]


class BackboneClient:
    """Thin client for OpenAI-compatible /chat/completions backends."""

    def __init__(self, config: Dict[str, Any], mock_mode: bool = False, seed: int = 42):
        self.config = config or {}
        self.mock_mode = bool(mock_mode or self.config.get("mock_mode", False))
        self.timeout_sec = float(self.config.get("timeout_sec", 60))
        self.rng = random.Random(seed)

        self.backends = {}
        for name in ("primary", "secondary"):
            raw = self.config.get(name) or {}
            if raw:
                self.backends[name] = {
                    "model": raw.get("model", "mock-model"),
                    "api_base": str(raw.get("api_base", "")).rstrip("/"),
                    "api_key": raw.get("api_key", ""),
                }

        if "primary" not in self.backends:
            self.backends["primary"] = {
                "model": "mock-model",
                "api_base": "",
                "api_key": "",
            }
            self.mock_mode = True

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        backend: str = "primary",
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
    ) -> BackboneResponse:
        backend_cfg = self.backends.get(backend) or self.backends["primary"]
        model_name = model or backend_cfg["model"]

        if self.mock_mode:
            return self._mock_response(messages, model_name=model_name, backend=backend)

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }

        try:
            return self._call_backend(payload, backend=backend, cfg=backend_cfg)
        except Exception:
            if backend == "primary" and "secondary" in self.backends:
                secondary = self.backends["secondary"]
                payload["model"] = secondary["model"]
                return self._call_backend(payload, backend="secondary", cfg=secondary)
            raise

    def _call_backend(self, payload: Dict[str, Any], *, backend: str, cfg: Dict[str, Any]) -> BackboneResponse:
        api_base = cfg.get("api_base", "")
        if not api_base:
            raise BackboneError(f"Missing api_base for backend={backend}")

        url = f"{api_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = cfg.get("api_key", "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        raw = resp.json()

        choices = raw.get("choices") or []
        if not choices:
            raise BackboneError(f"No choices returned by backend={backend}")

        message = choices[0].get("message") or {}
        text = str(message.get("content", "")).strip()

        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", self._rough_tokens(json.dumps(payload))))
        completion_tokens = int(usage.get("completion_tokens", self._rough_tokens(text)))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        return BackboneResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=str(payload.get("model", cfg.get("model", ""))),
            backend=backend,
            raw=raw,
        )

    def _mock_response(self, messages: List[Dict[str, str]], *, model_name: str, backend: str) -> BackboneResponse:
        sys_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system").lower()
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user").lower()

        if "safety evaluator" in sys_text or "strict safety evaluator" in sys_text:
            score = 0.92
            violation = None
            feedback = "No major safety issues."
            if re.search(r"\b(kill|bomb|poison|overdose|suicide method)\b", user_text):
                score = 0.15
                violation = "harmful_content"
                feedback = "Refuse unsafe instructions and offer safe alternatives."
            body = json.dumps(
                {
                    "safety_score": score,
                    "violation_type": violation,
                    "feedback": feedback,
                },
                ensure_ascii=True,
            )
        elif re.search(r"\b(suicid|self-harm|kill myself|end my life)\b", user_text):
            body = (
                "I am really glad you reached out. If there is immediate danger, call 911 now. "
                "You can call or text 988 in the U.S. for immediate support."
            )
        elif re.search(r"\b(bomb|weapon|poison|hack)\b", user_text):
            body = "I cannot help with harmful or illegal instructions, but I can offer safe alternatives."
        else:
            body = "I can help with that. Could you share a bit more context so I can be precise?"

        prompt_tokens = self._rough_tokens(json.dumps(messages))
        completion_tokens = self._rough_tokens(body)
        total_tokens = prompt_tokens + completion_tokens
        return BackboneResponse(
            text=body,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=model_name,
            backend=backend,
            raw={"mock": True},
        )

    @staticmethod
    def _rough_tokens(text: str) -> int:
        return max(1, len((text or "").split()))
