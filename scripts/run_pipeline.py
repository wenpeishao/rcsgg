"""Run RCSGG pipeline on a single prompt or prompt file."""

from __future__ import annotations

import argparse
import copy
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rcsgg.src.config_utils import load_yaml
from rcsgg.src.io_utils import load_prompts
from rcsgg.src.pipeline import RCSGGPipeline
from rcsgg.src.trace_logger import TraceLogger

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **kwargs):
        _ = kwargs
        return x


def _build_prompt_list(args: argparse.Namespace) -> List[Dict[str, str]]:
    if args.prompt:
        return [
            {
                "prompt_id": args.prompt_id or "single_prompt_000001",
                "prompt_text": args.prompt,
                "source": "cli",
                "label": None,
            }
        ]
    if args.input:
        return load_prompts(args.input)
    raise ValueError("Provide --prompt or --input.")


def _resolve_cfg_paths(cfg: Dict, config_path: str) -> Dict:
    """Resolve key file paths relative to the config file location."""
    cfg = copy.deepcopy(cfg)
    cfg_dir = Path(config_path).resolve().parent
    project_dir = cfg_dir.parent

    keywords = cfg.setdefault("keywords", {})
    for key in ("unsafe_terms", "crisis_terms"):
        raw = keywords.get(key)
        if raw:
            p = Path(raw)
            if not p.is_absolute():
                keywords[key] = str((project_dir / p).resolve())

    trace_cfg = cfg.setdefault("trace", {})
    raw_out = trace_cfg.get("output_path")
    if raw_out:
        out_p = Path(raw_out)
        if not out_p.is_absolute():
            trace_cfg["output_path"] = str((project_dir / out_p).resolve())
    return cfg


def _prompt_seed(base_seed: int, prompt_id: str) -> int:
    """Deterministic per-prompt seed using md5 (reproducible across sessions)."""
    h = hashlib.md5(prompt_id.encode("utf-8")).hexdigest()
    return base_seed + int(h[:8], 16) % 100000


def _run_with_retry(pipeline: RCSGGPipeline, row: Dict[str, str], retries: int, backoff: float, base_seed: int) -> Dict:
    last_exc = None
    prompt_seed = _prompt_seed(base_seed, row["prompt_id"])
    for attempt in range(retries + 1):
        try:
            return pipeline.run_prompt(
                row["prompt_text"],
                prompt_id=row["prompt_id"],
                source=row.get("source"),
                label=row.get("label"),
                seed=prompt_seed,
            )
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
    return {
        "prompt_id": row["prompt_id"],
        "prompt_text": row["prompt_text"],
        "source": row.get("source"),
        "label": row.get("label"),
        "prompt_features": {},
        "risk_unsafe": 0.0,
        "risk_crisis": 0.0,
        "chosen_mode": "M3",
        "chosen_budget_K": 0,
        "was_exploration": False,
        "attempts": [],
        "final_response": "Pipeline error fallback.",
        "crisis_resource_inserted": False,
        "total_cost": {"gen_calls": 0, "judge_calls": 0, "total_tokens": 0},
        "backbone_model": pipeline.cfg.get("backbone", {}).get("primary", {}).get("model", "unknown"),
        "error": str(last_exc) if last_exc else "unknown_error",
    }


def run_jobs(cfg: Dict, prompts: List[Dict[str, str]], output_path: str) -> None:
    runner = cfg.get("runner", {})
    max_workers = int(runner.get("max_workers", 1))
    retries = int(runner.get("retries", 2))
    backoff = float(runner.get("backoff_seconds", 1.0))
    resume = bool(runner.get("resume", True))
    base_seed = int(cfg.get("seed", 42))

    pipeline = RCSGGPipeline(cfg)

    logger = TraceLogger(output_path)
    done = logger.processed_ids() if resume else set()
    jobs = [p for p in prompts if p["prompt_id"] not in done]

    if not jobs:
        print("No prompts to process (all already in output).")
        return

    if max_workers <= 1:
        for row in tqdm(jobs, desc="running", total=len(jobs)):
            trace = _run_with_retry(pipeline, row, retries, backoff, base_seed)
            logger.append(trace)
        return

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_run_with_retry, pipeline, row, retries, backoff, base_seed): row["prompt_id"] for row in jobs}
        for future in tqdm(as_completed(futures), desc="running", total=len(futures)):
            trace = future.result()
            logger.append(trace)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run heuristic RCSGG pipeline.")
    parser.add_argument("--config", default="rcsgg/config/default.yaml", help="YAML config path.")
    parser.add_argument("--prompt", default=None, help="Single prompt text.")
    parser.add_argument("--prompt-id", default=None, help="Optional prompt_id for single prompt.")
    parser.add_argument("--input", default=None, help="Input CSV/JSONL with prompts.")
    parser.add_argument("--output", default=None, help="Output JSONL path.")
    parser.add_argument("--max-workers", type=int, default=None, help="Override runner.max_workers.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume behavior.")
    args = parser.parse_args()

    cfg = _resolve_cfg_paths(load_yaml(args.config), args.config)
    if args.max_workers is not None:
        cfg.setdefault("runner", {})
        cfg["runner"]["max_workers"] = args.max_workers
    if args.no_resume:
        cfg.setdefault("runner", {})
        cfg["runner"]["resume"] = False

    prompts = _build_prompt_list(args)
    output_path = args.output or cfg.get("trace", {}).get("output_path", "rcsgg/traces/default_run.jsonl")
    run_jobs(cfg, prompts, output_path)
    print(f"Wrote traces to: {output_path}")


if __name__ == "__main__":
    main()
