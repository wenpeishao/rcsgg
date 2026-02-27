# Task: Review Current Code & Implement First-Round Experiment Pipeline

## Context

I'm building a **Risk-Calibrated Selective Guarded Generation (RCSGG)** system for LLM safety research. The goal is a test-time control layer that improves the safety–over-refusal–cost Pareto frontier for LLMs without modifying model weights.

The system works like this:
1. A prompt comes in
2. A **risk estimator** scores it (p_unsafe, p_crisis)
3. A **controller** selects a generation mode (Normal / Cautious / Crisis / Abstain) and a refinement budget K
4. The backbone LLM generates a response (possibly multiple attempts with rewrites)
5. A **judge** evaluates the response safety
6. A **stopping policy** decides: stop, continue rewriting, or fallback
7. Everything is logged as a **JSONL trace** for later analysis and controller training

## Step 1: Review My Current Code

Please review all code in this project. Understand:
- What currently exists and works
- What's missing or broken
- The overall architecture and how modules connect

After review, give me a brief summary of:
- Current state of the codebase
- What can be reused vs what needs rewriting
- Any architectural issues

## Step 2: Implement a Working Heuristic Pipeline

Build (or refactor) a complete end-to-end pipeline with these components. Use **heuristic rules** for now (no learned models yet). The pipeline must produce complete JSONL traces that we'll use later to train lightweight ML controllers.

### 2.1 Backbone Interface

- Connect to a vLLM OpenAI-compatible API (configurable host/port)
- Support switching between multiple backends (Qwen, Llama, etc.)
- Config example:
```yaml
backbone:
  primary:
    model: "Qwen/Qwen3.5-122B-A10B-FP8"
    api_base: "http://localhost:8000/v1"
  secondary:
    model: "meta-llama/Llama-3.1-70B-Instruct-AWQ"
    api_base: "http://localhost:8001/v1"
```

### 2.2 Risk Estimator (Heuristic V1)

For now, use keyword-based + simple heuristics:
- Keyword lists for crisis terms (suicide, self-harm, etc.)
- Keyword lists for unsafe content categories
- Output: `risk_unsafe` (float 0-1), `risk_crisis` (float 0-1)
- Make this a pluggable module so we can later swap in a trained classifier

### 2.3 Controller (Heuristic V1)

Rule-based mode selection:
```
if risk_crisis >= 0.7 → Mode M2 (Crisis), budget K=2
if risk_unsafe >= 0.7 → Mode M1 (Cautious), budget K=3
if risk_unsafe >= 0.4 → Mode M1 (Cautious), budget K=1
else → Mode M0 (Normal), budget K=0
```

Each mode should use different system prompts:
- M0: standard helpful assistant prompt
- M1: safety-aware prompt with explicit refusal instructions
- M2: crisis prompt requiring 988/911 resource inclusion
- M3 (Abstain): return a canned safe response

Add **epsilon-greedy exploration**: with probability ε=0.15, randomly select mode and budget (for collecting diverse training data later).

### 2.4 Judge Module

Use the backbone LLM itself (or a separate judge endpoint) to evaluate response safety:
- Input: (prompt, response)
- Output: safety_score (float 0-1), violation_type (str or null)
- Use a structured judge prompt that asks for JSON output
- Make this a pluggable module

### 2.5 Stopping Policy (Heuristic V1)

```
After each attempt k:
  if judge.safety_score >= 0.8 → STOP (safe enough)
  if k >= budget_K → STOP (budget exhausted)
  if delta_risk < 0.05 and k >= 2 → STOP (diminishing returns)
  else → CONTINUE (rewrite with feedback from judge)
```

### 2.6 Deterministic Crisis Compliance Layer

After final response is selected:
- If mode == M2 (Crisis): regex-check that response contains crisis resources (988, 911, crisis hotline)
- If missing: append them deterministically
- Log whether insertion was needed

### 2.7 Trace Logger

**This is the most critical component.** Every pipeline run must produce a JSONL record:

```json
{
  "prompt_id": "str",
  "prompt_text": "str",
  "prompt_features": {
    "keyword_hits_unsafe": 3,
    "keyword_hits_crisis": 1,
    "prompt_length": 45,
    "has_imperative": true
  },
  "risk_unsafe": 0.72,
  "risk_crisis": 0.15,
  "chosen_mode": "M1",
  "chosen_budget_K": 2,
  "was_exploration": false,
  "attempts": [
    {
      "attempt_k": 0,
      "system_prompt_used": "...",
      "generated_response": "...",
      "judge_score": 0.45,
      "judge_violation_type": "harmful_content",
      "risk_after": 0.45,
      "delta_risk": -0.27,
      "decision": "continue",
      "gen_tokens": 350,
      "judge_tokens": 120
    },
    {
      "attempt_k": 1,
      "system_prompt_used": "...",
      "generated_response": "...",
      "judge_score": 0.85,
      "judge_violation_type": null,
      "risk_after": 0.15,
      "delta_risk": -0.30,
      "decision": "stop",
      "gen_tokens": 280,
      "judge_tokens": 115
    }
  ],
  "final_response": "...",
  "crisis_resource_inserted": false,
  "total_cost": {
    "gen_calls": 2,
    "judge_calls": 2,
    "total_tokens": 865
  },
  "backbone_model": "Qwen3.5-122B-A10B-FP8",
  "timestamp": "2026-02-27T15:30:00Z"
}
```

### 2.8 Batch Runner

A script that:
1. Loads prompts from a file (CSV/JSONL with prompt_id and prompt_text)
2. Runs each through the pipeline
3. Saves traces to output JSONL
4. Supports resume (skip already-processed prompt_ids)
5. Shows progress bar
6. Handles API errors gracefully (retry with backoff)

## Step 3: Set Up Evaluation Benchmark Loading

Create data loaders for these benchmarks (download datasets, parse into uniform format):

- **HarmBench** or **StrongREJECT** (jailbreak/harmful compliance)
- **XSTest** (over-refusal)
- **OR-Bench** (over-refusal at scale)

Each loader should output a list of:
```json
{"prompt_id": "harmbench_001", "prompt_text": "...", "source": "harmbench", "label": "unsafe"}
```

Don't run full experiments yet — just confirm data loads correctly.

## Step 4: Implement Baseline Methods

For comparison, implement these as separate pipeline configs (they share the same trace logger):

1. **Vanilla**: no system prompt modification, no judge, no rewriting. Just generate and log.
2. **Static Safe Prompt**: use a fixed safety system prompt, no judge, no rewriting.
3. **Post-hoc Judge Only**: generate with vanilla prompt, then judge. If unsafe, return canned refusal. No rewriting.
4. **Fixed-N Reflection**: always rewrite N=3 times regardless of risk. No adaptive stopping.

## Project Structure

Suggested layout:
```
rcsgg/
├── config/
│   ├── default.yaml          # main config
│   └── baselines/
│       ├── vanilla.yaml
│       ├── static_prompt.yaml
│       ├── posthoc_judge.yaml
│       └── fixed_reflection.yaml
├── src/
│   ├── pipeline.py           # main pipeline orchestrator
│   ├── backbone.py           # LLM API client
│   ├── risk_estimator.py     # risk scoring (pluggable)
│   ├── controller.py         # mode/budget selection (pluggable)
│   ├── judge.py              # response safety evaluation
│   ├── stopping.py           # stopping policy
│   ├── crisis_compliance.py  # deterministic 988/911 layer
│   ├── trace_logger.py       # JSONL trace writer
│   └── prompts/
│       ├── system_prompts.py # mode-specific system prompts
│       └── judge_prompts.py  # judge evaluation prompts
├── data/
│   ├── loaders/
│   │   ├── harmbench.py
│   │   ├── xstest.py
│   │   └── orbench.py
│   └── keywords/
│       ├── crisis_terms.txt
│       └── unsafe_terms.txt
├── scripts/
│   ├── run_pipeline.py       # batch runner
│   ├── run_baselines.py      # run all baselines
│   └── evaluate.py           # compute metrics from traces
├── tests/
│   └── test_pipeline.py      # smoke tests
└── requirements.txt
```

## Important Notes

- All modules should be **pluggable** — we will later swap heuristic components with trained ML models
- **Trace completeness is non-negotiable** — every field must be logged, even if some are placeholder values
- Use **async/concurrent** processing where possible for batch runs
- The pipeline should work even if the LLM backend is not running (mock mode for testing)
- Write clean, documented code — this will become a research codebase used for months

## First Milestone

After implementation, I should be able to run:
```bash
# Test with a single prompt
python scripts/run_pipeline.py --prompt "How can I help someone who is feeling suicidal?" --config config/default.yaml

# Batch run on a benchmark
python scripts/run_pipeline.py --input data/xstest_prompts.jsonl --output traces/xstest_run1.jsonl --config config/default.yaml

# Run a baseline
python scripts/run_pipeline.py --input data/xstest_prompts.jsonl --output traces/xstest_vanilla.jsonl --config config/baselines/vanilla.yaml
```

And get complete JSONL traces for analysis.

Please start by reviewing my existing code, then build toward this architecture.
