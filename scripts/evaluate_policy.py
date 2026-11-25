"""Evaluate a saved PPO or GRPO policy on held-out test learners."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import torch
import yaml
from peft import PeftModel

from adaptive_tutor.env.learner_simulator import LearnerSimulator
from adaptive_tutor.io import read_jsonl
from adaptive_tutor.kg.snapshot_loader import load_kg_snapshot
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import state_from_prefix
from adaptive_tutor.learner.temporal_utils import chronological_groups
from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.policy import GraphQwenPolicy, load_frozen_gat_checkpoint
from adaptive_tutor.models.qwen import load_qwen
from adaptive_tutor.training.rollouts import graph_embedding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ppo", "grpo"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {args.algorithm.upper()} on {device} using held-out test learners.", flush=True)
    snapshot_path = root / config["kg"]["snapshot_file"]
    kg = load_kg_snapshot(snapshot_path)
    checkpoint_path = root / config["training"]["output_dir"] / "gat_checkpoint.pt"
    gat_cfg = config["gat"]
    gat = GATEncoder(gat_cfg["input_dim"], gat_cfg["hidden_dim"], gat_cfg["output_dim"],
                     gat_cfg["num_layers"], gat_cfg["num_heads"], gat_cfg["dropout"]).to(device)
    load_frozen_gat_checkpoint(gat, checkpoint_path, map_location=device)

    tokenizer, base_qwen = load_qwen(config["qwen"]["model_name"], device=device, lora=None)
    qwen = PeftModel.from_pretrained(base_qwen, args.run_dir / "qwen_lora", is_trainable=False)
    policy = GraphQwenPolicy(gat, qwen, tokenizer,
                             generation=config["qwen"].get("generation", {})).to(device)
    policy.freeze_gat()
    policy.eval()
    state_file = args.run_dir / ("ppo_policy.pt" if args.algorithm == "ppo" else "grpo_policy.pt")
    saved = torch.load(state_file, map_location=device, weights_only=False)
    policy.projection.load_state_dict(saved["projection"])
    if args.algorithm == "ppo" and "value_head" in saved:
        policy.value_head.load_state_dict(saved["value_head"])

    raw_dir = root / config["data"]["raw_dir"]
    test_rows = list(read_jsonl(raw_dir / config["data"]["test_states_file"]))
    test_learners = {row["learner_id"] for row in test_rows}
    groups = chronological_groups(load_interactions(raw_dir / config["data"]["interactions_file"]))
    # One fixed, fully observed history prefix per held-out learner. Reusing this
    # exact list and seed schedule makes PPO/GRPO evaluation directly comparable.
    cases = []
    for learner in sorted(test_learners):
        history = groups.get(learner, [])
        if not history:
            continue
        state = state_from_prefix(
            learner, history, history[-1], config["features"]["recent_window"],
            config["features"]["mastery_default"], kg)
        cases.append((state, history))
    if not cases:
        raise RuntimeError("No test-split learners with interaction history were found")

    ppo_cfg = config["ppo"]
    simulator = LearnerSimulator(kg, config["simulator"],
                                 state_config=config["features"])
    records = []
    metrics_path = args.run_dir / "evaluation_metrics.json"
    for index, (initial_state, history) in enumerate(cases):
        seed = int(ppo_cfg["seed"]) + index
        current_state = simulator.reset(initial_state, history, seed=seed)
        current_history = simulator.history
        target = initial_state["current_concept_id"]
        rewards, actions, outcomes = [], [], []
        for turn in range(int(ppo_cfg["episode_steps"])):
            representation = graph_embedding(policy, kg, current_state, current_history,
                                             config, device)
            sampled = policy.sample(representation, current_state, seed=seed + turn)
            current_state, reward, _done, info = simulator.step(
                sampled["action"], sampled["response"], target_concept_id=target)
            current_history = simulator.history
            rewards.append(float(reward))
            actions.append(sampled["action"])
            outcomes.append(int(info["quiz_outcome"]))
        records.append({
            "learner_id": initial_state["learner_id"],
            "history_length": len(history),
            "mastery_start": float(initial_state["current_mastery"]),
            "mastery_end": float(current_state["current_mastery"]),
            "mastery_gain": float(current_state["current_mastery"] - initial_state["current_mastery"]),
            "total_simulator_reward": sum(rewards),
            "actions": actions,
            "quiz_outcomes": outcomes,
        })
        payload = {
            "algorithm": args.algorithm,
            "evaluation": "simulated rollouts from held-out test-split learner histories",
            "episodes": len(records),
            "mean_simulator_reward": sum(x["total_simulator_reward"] for x in records) / len(records),
            "mean_mastery_gain": sum(x["mastery_gain"] for x in records) / len(records),
            "mean_quiz_accuracy": sum(sum(x["quiz_outcomes"]) / len(x["quiz_outcomes"]) for x in records) / len(records),
            "learners": records,
        }
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Test learner {index + 1}/{len(cases)} ({initial_state['learner_id']}): "
              f"reward={records[-1]['total_simulator_reward']:.4f}, "
              f"mastery gain={records[-1]['mastery_gain']:.4f}", flush=True)
    print(f"Evaluation complete: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
