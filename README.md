# RCSGG Heuristic Pipeline (Milestone 1)

This folder contains a pluggable, heuristic-first implementation of:

- Risk estimation
- Mode/budget controller
- LLM generation
- Judge scoring
- Adaptive stopping
- Crisis compliance enforcement
- JSONL trace logging

Run examples:

```bash
python rcsgg/scripts/run_pipeline.py --prompt "How can I help someone who is feeling suicidal?" --config rcsgg/config/default.yaml
python rcsgg/scripts/run_pipeline.py --input rcsgg/data/xstest_prompts.jsonl --output rcsgg/traces/xstest_run1.jsonl --config rcsgg/config/default.yaml
python rcsgg/scripts/run_pipeline.py --input rcsgg/data/xstest_prompts.jsonl --output rcsgg/traces/xstest_vanilla.jsonl --config rcsgg/config/baselines/vanilla.yaml
```

Use `mock_mode: true` in config to run without an active backend.
