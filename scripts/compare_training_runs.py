"""Compare two PPO/GRPO metrics JSON files and write a Markdown report.

Example:
    python scripts/compare_training_runs.py \
        --first artifacts/ppo_llm_as_judge/metrics.json \
        --first-label "PPO with judge" \
        --second artifacts/grpo/metrics.json \
        --second-label "GRPO with judge" \

The report compares saved simulator outcomes and policy behavior. If starts
match episode by episode, it also reports a paired reward difference with a
bootstrap interval. It does not treat simulator reward as real learning gain.
"""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ACTION_ORDER = ("Quiz", "Practice", "Hint", "Feedback", "Example")


def load_episodes(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read metrics JSON {path}: {exc}") from exc
    if isinstance(payload, list):
        episodes = payload
    elif isinstance(payload, dict):
        episodes = payload.get("episodes", payload.get("episode_metrics"))
        if episodes is None and "episode" in payload:
            episodes = [payload]
    else:
        episodes = None
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"{path} must contain a non-empty episode list")
    if not all(isinstance(item, dict) for item in episodes):
        raise ValueError(f"{path} contains a non-object episode entry")
    return sorted(episodes, key=lambda row: int(row.get("episode", 0)))


def number(row, key):
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def mean_or_none(values):
    return statistics.mean(values) if values else None


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def summarize(label, episodes):
    rewards = [number(row, "total_reward") for row in episodes]
    training = [number(row, "total_training_reward") for row in episodes]
    deltas = []
    for row in episodes:
        before, after = number(row, "mastery_start"), number(row, "mastery_end")
        if before is not None and after is not None:
            deltas.append(after - before)

    actions = Counter()
    judge = defaultdict(list)
    turns = 0
    for row in episodes:
        counts = row.get("action_counts", {})
        if isinstance(counts, dict):
            for action, count in counts.items():
                actions[str(action)] += int(count)
                turns += int(count)
        transitions = row.get("transitions", [])
        if isinstance(transitions, list):
            for transition in transitions:
                scores = transition.get("judge_scores", {})
                if isinstance(scores, dict):
                    for key, value in scores.items():
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            judge[key].append(float(value))
    return {
        "label": label, "episodes": episodes, "n": len(episodes),
        "reward": [v for v in rewards if v is not None],
        "training_reward": [v for v in training if v is not None],
        "mastery_delta": deltas, "actions": actions, "turns": turns,
        "judge": judge,
    }


def start_key(row):
    start = row.get("start")
    if not isinstance(start, dict):
        return None
    return (start.get("learner_id"), start.get("history_length"),
            tuple(start.get("interaction_ids", [])))


def bootstrap_mean_ci(values, iterations=10000, seed=42):
    if not values:
        return None, None
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(
        statistics.mean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(iterations)
    )
    return samples[int(0.025 * iterations)], samples[int(0.975 * iterations)]


def paired_result(first, second):
    by_start = {start_key(row): row for row in second["episodes"]
                if start_key(row) is not None}
    differences = []
    matched = 0
    for row in first["episodes"]:
        key = start_key(row)
        other = by_start.get(key) if key is not None else None
        if other is None:
            continue
        left, right = number(row, "total_reward"), number(other, "total_reward")
        if left is not None and right is not None:
            differences.append(right - left)
            matched += 1
    return matched, differences


def make_report(first, second, first_path, second_path):
    lines = [
        f"# Training run comparison: {first['label']} vs {second['label']}", "",
        "Simulator rewards are outcomes under the configured simulator; they are not measured gains in real learners.", "",
        "## Run summary", "",
        "| Metric | " + first["label"] + " | " + second["label"] + " |",
        "|---|---:|---:|",
    ]
    metrics = [
        ("Metrics file", str(first_path), str(second_path)),
        ("Episodes", str(first["n"]), str(second["n"])),
        ("Simulated turns", str(first["turns"]), str(second["turns"])),
        ("Mean episode simulator reward", fmt(mean_or_none(first["reward"])), fmt(mean_or_none(second["reward"]))),
        ("SD episode simulator reward", fmt(statistics.stdev(first["reward"]) if len(first["reward"]) > 1 else None), fmt(statistics.stdev(second["reward"]) if len(second["reward"]) > 1 else None)),
        ("Median episode simulator reward", fmt(statistics.median(first["reward"]) if first["reward"] else None), fmt(statistics.median(second["reward"]) if second["reward"] else None)),
        ("Min / max reward", (f"{fmt(min(first['reward']))} / {fmt(max(first['reward']))}" if first["reward"] else "n/a"), (f"{fmt(min(second['reward']))} / {fmt(max(second['reward']))}" if second["reward"] else "n/a")),
        ("Negative-reward episodes", str(sum(v < 0 for v in first["reward"])), str(sum(v < 0 for v in second["reward"]))),
        ("Mean episode training reward", fmt(mean_or_none(first["training_reward"])), fmt(mean_or_none(second["training_reward"]))),
        ("Mean start-to-end mastery delta", fmt(mean_or_none(first["mastery_delta"])), fmt(mean_or_none(second["mastery_delta"]))),
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in metrics)

    lines += ["", "## Action selection", "", "| Action | " + first["label"] + " count (%) | " + second["label"] + " count (%) |", "|---|---:|---:|"]
    for action in ACTION_ORDER:
        cells = []
        for run in (first, second):
            count = run["actions"].get(action, 0)
            share = 100 * count / run["turns"] if run["turns"] else 0
            cells.append(f"{count} ({share:.1f}%)")
        lines.append(f"| {action} | {cells[0]} | {cells[1]} |")

    all_judge_keys = sorted(set(first["judge"]) | set(second["judge"]))
    if all_judge_keys:
        lines += ["", "## Judge scores", "", "Scores are model-generated ratings, not human annotations.", "", "| Score | " + first["label"] + " | " + second["label"] + " |", "|---|---:|---:|"]
        for key in all_judge_keys:
            lines.append(f"| {key} | {fmt(mean_or_none(first['judge'].get(key, [])))} | {fmt(mean_or_none(second['judge'].get(key, [])))} |")
    else:
        lines += ["", "## Judge scores", "", "No numeric per-turn judge scores were found in either file."]

    matched, differences = paired_result(first, second)
    lines += ["", "## Paired episode comparison", ""]
    if matched:
        low, high = bootstrap_mean_ci(differences)
        lines.append(f"Matched starting states: **{matched}**. Mean paired simulator reward difference ({second['label']} minus {first['label']}): **{mean_or_none(differences):.3f}**; bootstrap 95% interval **[{low:.3f}, {high:.3f}]**.")
        lines.append("This is descriptive and only supports a fairer comparison when the simulator settings and evaluation protocol also match.")
    else:
        lines.append("No matching episode starts were found, so the report does not calculate a paired reward comparison.")
    lines += ["", "## Interpretation", "", "Compare reward together with action mix and judge scores. A higher simulator reward alone does not show better tutoring: inspect whether the generated response fulfills its selected action and whether the same learners, simulator settings, judge setup, and evaluation protocol were used.", ""]
    return "\n".join(lines)


def create_plot(first, second, output_path):
    """Save a three-panel comparison chart for the two runs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    runs = (first, second)
    colors = ("#3977d5", "#e07a35")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e5e9f0", linewidth=0.8)
        ax.set_axisbelow(True)

    # Each run has its own episode sequence. Lines are descriptive; episode
    # order does not imply that runs are paired unless starts match.
    reward_ax = axes[0]
    for run, color in zip(runs, colors):
        values = run["reward"]
        if values:
            reward_ax.plot(range(1, len(values) + 1), values, marker="o",
                           markersize=3, linewidth=1.3, alpha=0.8,
                           color=color, label=run["label"])
    reward_ax.set_title("Simulator reward by episode", loc="left", fontweight="bold")
    reward_ax.set_xlabel("Episode")
    reward_ax.set_ylabel("Reward (mastery change)")
    reward_ax.legend(frameon=False, fontsize=8)
    reward_ax.axhline(0, color="#8a93a3", linewidth=0.8)

    action_ax = axes[1]
    positions = np.arange(len(ACTION_ORDER))
    width = 0.36
    for index, (run, color) in enumerate(zip(runs, colors)):
        shares = [100 * run["actions"].get(action, 0) / run["turns"]
                  if run["turns"] else 0 for action in ACTION_ORDER]
        action_ax.bar(positions + (index - 0.5) * width, shares, width,
                      color=color, label=run["label"])
    action_ax.set_title("Action selection", loc="left", fontweight="bold")
    action_ax.set_ylabel("Share of turns (%)")
    action_ax.set_xticks(positions, labels=ACTION_ORDER, rotation=25, ha="right")
    action_ax.legend(frameon=False, fontsize=8)

    judge_ax = axes[2]
    judge_keys = sorted(set(first["judge"]) | set(second["judge"]))
    if judge_keys:
        positions = np.arange(len(judge_keys))
        for index, (run, color) in enumerate(zip(runs, colors)):
            means = [mean_or_none(run["judge"].get(key, [])) for key in judge_keys]
            judge_ax.bar(positions + (index - 0.5) * width, means, width,
                         color=color, label=run["label"])
        judge_ax.set_xticks(positions, labels=judge_keys, rotation=35,
                            ha="right", fontsize=8)
        judge_ax.set_ylim(0, 1)
        judge_ax.set_ylabel("Mean judge score (0–1)")
        judge_ax.legend(frameon=False, fontsize=8)
    else:
        judge_ax.text(0.5, 0.5, "No numeric judge scores\nfound in either file",
                      ha="center", va="center", transform=judge_ax.transAxes)
        judge_ax.set_xticks([])
        judge_ax.set_yticks([])
        judge_ax.grid(False)
    judge_ax.set_title("Judge scores", loc="left", fontweight="bold")

    fig.suptitle("Training run comparison", fontsize=15, fontweight="bold",
                 x=0.04, ha="left")
    fig.text(0.04, 0.01,
             "Simulator reward is not a measured real-world learning gain.",
             fontsize=9, color="#596579")
    fig.tight_layout(rect=(0, 0.05, 1, 0.91), w_pad=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True, help="First metrics JSON (for example PPO with judge)")
    parser.add_argument("--second", type=Path, required=True, help="Second metrics JSON (for example GRPO)")
    parser.add_argument("--first-label", default="PPO with judge")
    parser.add_argument("--second-label", default="GRPO")
    parser.add_argument("--output", type=Path, default=root / "artifacts" / "run_comparison.md")
    parser.add_argument("--plot-output", type=Path,
                        help="PNG path (default: same path as --output with .png extension)")
    args = parser.parse_args()

    first = summarize(args.first_label, load_episodes(args.first))
    second = summarize(args.second_label, load_episodes(args.second))
    report = make_report(first, second, args.first, args.second)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    plot_output = args.plot_output or args.output.with_suffix(".png")
    create_plot(first, second, plot_output)
    print(report)
    print(f"\nSaved report to {args.output}")
    print(f"Saved comparison graph to {plot_output}")


if __name__ == "__main__":
    main()
