"""Run GRPO training, then evaluate the resulting policy."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml


root = Path(__file__).resolve().parents[1]


def configured_output_dir():
    config_path = root / "configs" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    grpo_config = config.get("grpo", {})
    output_dir = Path(grpo_config["output_dir"] if "output_dir" in grpo_config
                      else "artifacts/grpo")
    return output_dir if output_dir.is_absolute() else root / output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow training to replace files in the configured GRPO output directory",
    )
    args = parser.parse_args()

    output_dir = configured_output_dir()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        parser.error(
            f"{output_dir} already contains files. Training starts from episode 1; "
            "back up the existing run or pass --overwrite to replace its outputs."
        )

    python = sys.executable
    print("=== Train GRPO ===", flush=True)
    subprocess.run(
        [python, "-u", str(root / "scripts" / "train_grpo.py")],
        cwd=root,
        check=True,
    )

    print("=== Evaluate GRPO ===", flush=True)
    subprocess.run(
        [
            python,
            "-u",
            str(root / "scripts" / "evaluate_policy.py"),
            "--algorithm",
            "grpo",
            "--run-dir",
            str(output_dir),
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
