"""Run all project agents in sequence from the project root."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    "test_all_states",
    "test_campaign_agent",
    "test_content_agent",
    "test_enrollment_agent",
    "test_analytics_agent",
]


def run_step(module_name: str) -> None:
    print(f"\n{'=' * 80}")
    print(f"Running: {module_name}")
    print(f"{'=' * 80}\n")

    result = subprocess.run(
        [sys.executable, "-m", f"app.{module_name}"],
        cwd=str(PROJECT_ROOT),
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Step failed: {module_name} (exit code {result.returncode})")


def main() -> None:
    for step in STEPS:
        run_step(step)

    print("\n" + "=" * 80)
    print("All agents completed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nAll agents run aborted: {exc}")
        raise
