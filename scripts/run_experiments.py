"""Run PPO training/evaluation followed by GRPO training/evaluation."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]


def run_phase(name, command, log_path):
    print(f"\n=== {name} ===", flush=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        result = process.wait()
    elapsed = time.perf_counter() - started
    print(f"{name} {'completed' if result == 0 else f'failed (exit {result})'} "
          f"after {elapsed / 3600:.2f} hours. Log: {log_path}", flush=True)
    if result:
        raise subprocess.CalledProcessError(result, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        help="Directory for phase logs (default: artifacts/runs/<timestamp>)")
    args = parser.parse_args()
    run_dir = args.run_dir or root / "artifacts" / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    run_phase("Train PPO", [python, "-u", "scripts/train_ppo.py"], run_dir / "train_ppo.log")
    run_phase("Evaluate PPO", [python, "-u", "scripts/evaluate_policy.py", "--algorithm", "ppo",
                                "--run-dir", str(root / "artifacts/ppo")],
              run_dir / "evaluate_ppo.log")
    run_phase("Train GRPO", [python, "-u", "scripts/train_grpo.py"], run_dir / "train_grpo.log")
    run_phase("Evaluate GRPO", [python, "-u", "scripts/evaluate_policy.py", "--algorithm", "grpo",
                                 "--run-dir", str(root / "artifacts/grpo")],
              run_dir / "evaluate_grpo.log")
    ppo_eval = json.loads((root / "artifacts/ppo/evaluation_metrics.json").read_text(encoding="utf-8"))
    grpo_eval = json.loads((root / "artifacts/grpo/evaluation_metrics.json").read_text(encoding="utf-8"))
    comparison = {
        "evaluation": "simulated rollouts from the same held-out test learners and seeds",
        "ppo": {key: ppo_eval[key] for key in
                ("episodes", "mean_simulator_reward", "mean_mastery_gain", "mean_quiz_accuracy")},
        "grpo": {key: grpo_eval[key] for key in
                 ("episodes", "mean_simulator_reward", "mean_mastery_gain", "mean_quiz_accuracy")},
    }
    comparison_path = run_dir / "evaluation_comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"\nHeld-out evaluation comparison: {comparison_path}", flush=True)
    print(json.dumps(comparison, indent=2), flush=True)
    print(f"\nAll phases completed. Logs: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
