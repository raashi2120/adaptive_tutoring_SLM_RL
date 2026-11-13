"""PPO fine-tuning of Qwen action+response generation in the learner simulator."""
import json
import time
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import torch
import yaml

from adaptive_tutor.env.learner_simulator import LearnerSimulator
from adaptive_tutor.io import read_jsonl
from adaptive_tutor.kg.neo4j_loader import load_kg
from adaptive_tutor.kg.snapshot_loader import load_kg_snapshot
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.temporal_utils import chronological_groups
from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.policy import GraphQwenPolicy, load_frozen_gat_checkpoint
from adaptive_tutor.models.qwen import load_qwen
from adaptive_tutor.training.ppo import make_ppo_optimizer, ppo_update
from adaptive_tutor.training.rollouts import collect_episode
from adaptive_tutor.training.starts import choose_start, describe_start
from adaptive_tutor.training.llm_judge import build_tutor_judge
from adaptive_tutor.training.gpu_memory import (
    format_gpu_memory, gpu_memory_snapshot, reset_gpu_memory_peak,
)


def build_gat(config, device, checkpoint_path):
    g = config["gat"]
    gat = GATEncoder(g["input_dim"], g["hidden_dim"], g["output_dim"],
                     g["num_layers"], g["num_heads"], g["dropout"]).to(device)
    load_frozen_gat_checkpoint(gat, checkpoint_path, map_location=device)
    return gat


def save_progress(output_dir, episode, metrics, policy, tokenizer, config):
    """Persist the latest completed PPO episode and cumulative metrics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "ppo_policy.pt"
    temporary_checkpoint = output_dir / "ppo_policy.pt.tmp"
    torch.save({"projection": policy.projection.state_dict(),
                "value_head": policy.value_head.state_dict(),
                "completed_episodes": episode,
                "config": config}, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)

    metrics_path = output_dir / "metrics.json"
    temporary_metrics = output_dir / "metrics.json.tmp"
    temporary_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temporary_metrics.replace(metrics_path)

    qwen_out = output_dir / "qwen_lora"
    qwen_out.mkdir(parents=True, exist_ok=True)
    policy.qwen.save_pretrained(qwen_out)
    tokenizer.save_pretrained(qwen_out)


def main():
    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    ppo_cfg = config["ppo"]
    judge = build_tutor_judge(config, root)
    print(f"{judge.provider.title()} judge enabled." if judge else "LLM judge disabled.", flush=True)
    torch.manual_seed(ppo_cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = root / config["training"]["output_dir"] / "gat_checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing {checkpoint_path}; run `python scripts/train.py` to pretrain GAT first")

    snapshot_path = config["kg"].get("snapshot_file")
    if snapshot_path:
        kg = load_kg_snapshot(root / snapshot_path)
        print(f"Loaded KG snapshot from {root / snapshot_path}", flush=True)
    else:
        kg = load_kg()
        print("Loaded KG from Neo4j", flush=True)
    raw_dir = root / config["data"]["raw_dir"]
    interactions = load_interactions(raw_dir / config["data"]["interactions_file"])
    groups = chronological_groups(interactions)
    train_learners = {row["learner_id"] for row in read_jsonl(
        raw_dir / config["data"]["train_states_file"])}

    print(f"Loading frozen GAT checkpoint from {checkpoint_path}...", flush=True)
    gat = build_gat(config, device, checkpoint_path)
    print("Frozen GAT checkpoint loaded.", flush=True)
    print(f"Loading Qwen model {config['qwen']['model_name']} on {device}...", flush=True)
    tokenizer, qwen = load_qwen(
        config["qwen"]["model_name"], device=device,
        lora=config["qwen"].get("lora"))
    print("Qwen model and tokenizer loaded.", flush=True)
    policy = GraphQwenPolicy(gat, qwen, tokenizer,
                             generation=config["qwen"].get("generation", {})).to(device)
    policy.freeze_gat()
    print("Policy initialized; preparing PPO optimizer and simulator...", flush=True)
    optimizer = make_ppo_optimizer(policy, ppo_cfg["learning_rate"],
                                   ppo_cfg.get("weight_decay", 0.01))
    simulator = LearnerSimulator(
        kg, config["simulator"], seed=config["simulator"]["seed"],
        state_config=config["features"])
    reset_gpu_memory_peak(device)
    print(format_gpu_memory(gpu_memory_snapshot(device)), flush=True)
    output_dir = root / ppo_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = []

    for episode in range(ppo_cfg["episodes"]):
        reset_gpu_memory_peak(device)
        episode_started = time.perf_counter()
        print(f"Episode {episode + 1}/{ppo_cfg['episodes']}: choosing start state...", flush=True)
        state, history = choose_start(groups, train_learners,
                                      ppo_cfg["seed"] + episode, config, kg)
        print(f"Episode {episode + 1}/{ppo_cfg['episodes']}: collecting {ppo_cfg['episode_steps']} rollout turns...", flush=True)
        def report_turn(turn, status):
            print(f"Episode {episode + 1}/{ppo_cfg['episodes']}: turn {turn}/{ppo_cfg['episode_steps']} {status}.", flush=True)
        transitions, advantages, returns, logs = collect_episode(
            policy, simulator, kg, state, history, config, device,
            ppo_cfg["seed"] + episode, progress_callback=report_turn,
            judge=judge)
        print(f"Episode {episode + 1}/{ppo_cfg['episodes']}: rollout complete; running {ppo_cfg['ppo_epochs']} PPO updates...", flush=True)
        episode_metrics = []
        for _ in range(ppo_cfg["ppo_epochs"]):
            stats = ppo_update(
                policy, optimizer, transitions, advantages, returns,
                clip_range=ppo_cfg["clip_range"],
                kl_coefficient=ppo_cfg["kl_coefficient"],
                value_coefficient=ppo_cfg["value_coefficient"],
                entropy_coefficient=ppo_cfg["entropy_coefficient"],
                max_grad_norm=ppo_cfg["max_grad_norm"])
            episode_metrics.append({key: float(value.cpu()) for key, value in stats.items()})
        memory = gpu_memory_snapshot(device)
        metrics.append({
            "episode": episode + 1,
            "start": describe_start(state, history),
            "gpu_memory": memory,
            "total_reward": sum(item["simulator_reward"] for item in transitions),
            "total_training_reward": sum(item["reward"] for item in transitions),
            "total_judge_reward": sum(item["judge_reward"] for item in transitions),
            "mastery_start": logs[0]["mastery_before"],
            "mastery_end": logs[-1]["mastery_after"],
            "action_counts": {action: sum(item["action"] == action for item in logs)
                              for action in ("Quiz", "Practice", "Hint", "Feedback", "Example")},
            "updates": episode_metrics,
            "transitions": logs,
        })
        save_progress(output_dir, episode + 1, metrics, policy, tokenizer, config)
        print(f"Saved checkpoint and cumulative metrics after episode {episode + 1}.", flush=True)
        print(f"Episode {episode + 1}/{ppo_cfg['episodes']} complete; "
              f"reward={metrics[-1]['total_reward']:.4f}; "
              f"{format_gpu_memory(memory)}; "
              f"elapsed={time.perf_counter() - episode_started:.1f}s", flush=True)

    print(f"All episodes complete. Latest PPO results are saved in {output_dir}")


if __name__ == "__main__":
    main()
