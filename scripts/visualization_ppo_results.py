"""Plot episode rewards and action choices from PPO simulator metrics."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = ROOT / "artifacts" / "ppo" / "metrics.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "ppo" / "ppo_results.png"
ACTION_ORDER = ("Quiz", "Feedback", "Hint", "Practice", "Example")


def create_figure(episodes):
    if not episodes:
        raise ValueError("Metrics file contains no episodes")

    episode_numbers = [int(row.get("episode", index + 1))
                       for index, row in enumerate(episodes)]
    rewards = [float(row["total_reward"]) for row in episodes]
    mean_reward = sum(rewards) / len(rewards)
    action_counts = {
        action: sum(int(row.get("action_counts", {}).get(action, 0))
                    for row in episodes)
        for action in ACTION_ORDER
    }
    total_turns = sum(action_counts.values())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#172033",
        "axes.labelcolor": "#172033",
        "xtick.color": "#435069",
        "ytick.color": "#435069",
    })
    fig, (reward_ax, action_ax) = plt.subplots(
        2, 1, figsize=(10, 7.4), gridspec_kw={"height_ratios": [1.2, 1]})
    fig.patch.set_facecolor("white")

    for ax in (reward_ax, action_ax):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd2df")
        ax.spines["bottom"].set_color("#cbd2df")

    reward_ax.scatter(episode_numbers, rewards, s=34, color="#3977d5",
                      edgecolors="white", linewidths=0.5, zorder=3)
    reward_ax.axhline(mean_reward, color="#c16b24", linewidth=1.8,
                      linestyle=(0, (5, 4)),
                      label=f"Mean reward: {mean_reward:.3f}")
    reward_ax.set_title("Simulated reward by episode", loc="left", pad=12,
                        fontsize=14, fontweight="bold")
    reward_ax.set_xlabel("Episode")
    reward_ax.set_ylabel("Reward (mastery change)")
    reward_ax.set_xlim(0.5, max(episode_numbers) + 0.5)
    reward_ax.set_xticks([tick for tick in (1, 10, 20, 30, 40, 50)
                          if tick <= max(episode_numbers)])
    reward_ax.set_ylim(bottom=0)
    reward_ax.grid(axis="y", color="#e5e9f0", linewidth=0.8)
    reward_ax.legend(frameon=False, loc="upper right")

    counts = [action_counts[action] for action in ACTION_ORDER]
    positions = list(range(len(ACTION_ORDER)))
    action_ax.barh(positions, counts, color="#3977d5", height=0.62)
    action_ax.set_yticks(positions, labels=ACTION_ORDER)
    action_ax.invert_yaxis()
    action_ax.set_title("Tutoring strategies selected", loc="left", pad=12,
                        fontsize=14, fontweight="bold")
    action_ax.set_xlabel("Selections (count)")
    largest = max(counts, default=0)
    action_ax.set_xlim(0, largest * 1.28 + 1)
    action_ax.grid(axis="x", color="#e5e9f0", linewidth=0.8)
    action_ax.set_axisbelow(True)
    for position, count in zip(positions, counts):
        share = 100 * count / total_turns if total_turns else 0
        action_ax.text(count + largest * 0.018 + 0.5, position,
                       f"{count}  ({share:.1f}%)", va="center",
                       color="#172033", fontsize=9)

    fig.tight_layout(pad=2.2, h_pad=2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_METRICS,
                        help="PPO metrics JSON file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="PNG path for the chart")
    args = parser.parse_args()

    episodes = json.loads(args.input.read_text(encoding="utf-8"))
    fig = create_figure(episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PPO results chart to {args.output}")


if __name__ == "__main__":
    main()
