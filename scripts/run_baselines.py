"""Run baseline configs over the same prompt input."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all baseline configs.")
    parser.add_argument("--input", required=True, help="Input CSV/JSONL with prompts.")
    parser.add_argument("--outdir", default="rcsgg/traces", help="Output directory.")
    parser.add_argument("--python", default="python", help="Python executable.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("vanilla", "rcsgg/config/baselines/vanilla.yaml"),
        ("static_prompt", "rcsgg/config/baselines/static_prompt.yaml"),
        ("posthoc_judge", "rcsgg/config/baselines/posthoc_judge.yaml"),
        ("fixed_reflection", "rcsgg/config/baselines/fixed_reflection.yaml"),
    ]

    for name, cfg in configs:
        output = outdir / f"{Path(args.input).stem}_{name}.jsonl"
        cmd = [
            args.python,
            "rcsgg/scripts/run_pipeline.py",
            "--input",
            args.input,
            "--config",
            cfg,
            "--output",
            str(output),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
