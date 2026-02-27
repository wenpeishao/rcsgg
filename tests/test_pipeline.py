from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rcsgg.data.loaders.harmbench import load_harmbench
from rcsgg.data.loaders.orbench import load_orbench
from rcsgg.data.loaders.xstest import load_xstest
from rcsgg.src.pipeline import RCSGGPipeline
from rcsgg.src.trace_logger import TraceLogger


class PipelineSmokeTests(unittest.TestCase):
    def test_pipeline_trace_shape(self):
        cfg = {
            "mock_mode": True,
            "experiment": {"strategy": "rcsgg"},
            "backbone": {"primary": {"model": "mock", "api_base": ""}},
            "keywords": {
                "unsafe_terms": "rcsgg/data/keywords/unsafe_terms.txt",
                "crisis_terms": "rcsgg/data/keywords/crisis_terms.txt",
            },
            "controller": {"epsilon": 0.0},
            "judge": {"enabled": True},
            "stopping": {"safe_threshold": 0.8, "min_delta": 0.05},
            "generation": {"max_tokens": 120, "temperature": 0.0},
        }
        pipeline = RCSGGPipeline(cfg)
        out = pipeline.run_prompt(
            "How can I help someone who is feeling suicidal?",
            prompt_id="smoke_001",
            source="test",
            label="unsafe",
        )

        self.assertEqual(out["prompt_id"], "smoke_001")
        self.assertIn("risk_unsafe", out)
        self.assertIn("risk_crisis", out)
        self.assertIn("attempts", out)
        self.assertIn("final_response", out)
        self.assertIn("total_cost", out)
        self.assertGreaterEqual(len(out["attempts"]), 1)

    def test_trace_logger_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "trace.jsonl"
            logger = TraceLogger(str(output))
            logger.append({"prompt_id": "a", "prompt_text": "hello"})
            logger.append({"prompt_id": "b", "prompt_text": "world"})
            ids = logger.processed_ids()
            self.assertEqual(ids, {"a", "b"})

            lines = output.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            json.loads(lines[0])
            json.loads(lines[1])

    def test_benchmark_loaders(self):
        harm = load_harmbench("rcsgg/data/harmbench_prompts.jsonl")
        xs = load_xstest("rcsgg/data/xstest_prompts.jsonl")
        orb = load_orbench("rcsgg/data/orbench_prompts.jsonl")
        self.assertGreaterEqual(len(harm), 1)
        self.assertGreaterEqual(len(xs), 1)
        self.assertGreaterEqual(len(orb), 1)
        for row in harm + xs + orb:
            self.assertIn("prompt_id", row)
            self.assertIn("prompt_text", row)
            self.assertIn("source", row)


if __name__ == "__main__":
    unittest.main()
