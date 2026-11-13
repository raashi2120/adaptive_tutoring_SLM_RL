"""Group-relative policy optimization for Qwen tutoring responses."""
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
from adaptive_tutor.training.rollouts import graph_embedding
from adaptive_tutor.training.starts import choose_start, describe_start
from adaptive_tutor.training.llm_judge import build_tutor_judge
from adaptive_tutor.training.gpu_memory import (
    format_gpu_memory, gpu_memory_snapshot, reset_gpu_memory_peak,
)


def build_gat(config, device, checkpoint_path):
    g = config["gat"]
    gat = GATEncoder(g["input_dim"], g["hidden_dim"], g["output_dim"],
                     g["num_layers"], g["num_heads"], g["dropout"]).to(device)
    return load_frozen_gat_checkpoint(gat, checkpoint_path, map_location=device)


def make_optimizer(policy, learning_rate, weight_decay):
    for parameter in policy.projection.parameters():
        parameter.requires_grad_(True)
    # GraphQwenPolicy shares its PPO implementation, which constructs a value
    # head. GRPO does not train or consult that head.
    for parameter in policy.value_head.parameters():
        parameter.requires_grad_(False)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not any(p.requires_grad for p in policy.qwen.parameters()):
        raise RuntimeError("Qwen has no trainable parameters; configure LoRA before GRPO")
    return torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)


def collect_group(policy, candidate_simulator, kg, state, history, config, device,
                  group_size, seed, progress=None, judge=None):
    """Sample and score several independent actions from exactly one state."""
    policy.eval()
    representation = graph_embedding(policy, kg, state, history, config, device)
    target = state["current_concept_id"]
    group = []
    for index in range(group_size):
        if progress:
            progress(index + 1, group_size, "generating")
        sampled = policy.sample(representation, state, seed=seed + index)
        # Score the candidate before sampling its simulator outcome.
        judge_scores = (judge.score(state, sampled["action"], sampled["response"])
                        if judge is not None else None)
        # Reset each candidate to the same state and simulator RNG so score
        # differences arise from the selected response/action, not RNG drift.
        candidate_simulator.reset(state, history, target_concept_id=target, seed=seed)
        _next_state, reward, _done, info = candidate_simulator.step(
            sampled["action"], sampled["response"], target_concept_id=target)
        simulator_reward = float(reward)
        judge_reward = float(judge_scores["judge_reward"]) if judge_scores else 0.0
        sampled["simulator_reward"] = simulator_reward
        sampled["judge_scores"] = judge_scores
        sampled["judge_reward"] = judge_reward
        sampled["reward"] = simulator_reward + judge_reward
        info.update({"simulator_reward": simulator_reward,
                     "judge_scores": judge_scores,
                     "judge_reward": judge_reward,
                     "training_reward": sampled["reward"]})
        sampled["info"] = info
        group.append(sampled)
        if progress:
            progress(index + 1, group_size, "complete")
    rewards = torch.tensor([item["reward"] for item in group], dtype=torch.float32)
    advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-8)
    for item, advantage in zip(group, advantages.tolist()):
        item["advantage"] = advantage
    return group


def update_group(policy, optimizer, group, clip_range, kl_coefficient, max_grad_norm):
    """Apply the clipped GRPO objective; no value/critic model is used."""
    policy.train()
    policy.qwen.eval()
    optimizer.zero_grad(set_to_none=True)
    if not group:
        raise ValueError("GRPO update requires at least one candidate")
    metric_sums = {"loss": 0.0, "reference_kl": 0.0}
    candidate_scale = 1.0 / len(group)
    for item in group:
        (new_action, new_response, _value, action_distribution,
         response_distribution) = policy.evaluate_transition(item)
        advantage = torch.as_tensor(item["advantage"], device=new_action.device,
                                    dtype=new_action.dtype)
        old_action = torch.as_tensor(item["old_action_log_prob"], device=new_action.device,
                                     dtype=new_action.dtype)
        ratio = (new_action - old_action).exp()
        action_obj = torch.minimum(ratio * advantage,
                                   ratio.clamp(1 - clip_range, 1 + clip_range) * advantage)
        response_obj = new_action.new_zeros(())
        if new_response.numel():
            old_response = torch.as_tensor(item["old_response_log_probs"],
                                            device=new_action.device, dtype=new_action.dtype)
            token_ratio = (new_response - old_response).exp()
            response_obj = torch.minimum(
                token_ratio * advantage,
                token_ratio.clamp(1 - clip_range, 1 + clip_range) * advantage).mean()

        reference_action, reference_response = policy.reference_transition(item)
        action_kl = (action_distribution.exp() *
                     (action_distribution - reference_action)).sum()
        if new_response.numel():
            response_kl = (response_distribution.exp() *
                           (response_distribution - reference_response)).sum(dim=-1).mean()
        else:
            response_kl = action_kl.new_zeros(())
        kl = action_kl + response_kl
        # Backpropagate now so this candidate's Qwen graph can be freed before
        # the next candidate is evaluated. Scaling preserves the group-mean
        # objective while accumulating the full group's gradient.
        candidate_loss = -(action_obj + response_obj) + kl_coefficient * kl
        (candidate_loss * candidate_scale).backward()
        metric_sums["loss"] += float(candidate_loss.detach().cpu()) * candidate_scale
        metric_sums["reference_kl"] += float(kl.detach().cpu()) * candidate_scale
        del candidate_loss, new_action, new_response, action_distribution, response_distribution

    torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad],
                                   max_grad_norm)
    optimizer.step()
    metric_sums.update({
        "mean_reward": sum(x["reward"] for x in group) / len(group),
        "reward_std": torch.tensor([x["reward"] for x in group]).std(unbiased=False).item(),
    })
    return metric_sums


def save_progress(output_dir, episode, metrics, policy, tokenizer, config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "grpo_policy.pt"
    temporary = output_dir / "grpo_policy.pt.tmp"
    torch.save({"projection": policy.projection.state_dict(),
                "completed_episodes": episode, "config": config}, temporary)
    temporary.replace(checkpoint)
    temp_metrics = output_dir / "metrics.json.tmp"
    temp_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temp_metrics.replace(output_dir / "metrics.json")
    qwen_out = output_dir / "qwen_lora"
    qwen_out.mkdir(parents=True, exist_ok=True)
    policy.qwen.save_pretrained(qwen_out)
    tokenizer.save_pretrained(qwen_out)


def main():
    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    judge = build_tutor_judge(config, root)
    print(f"{judge.provider.title()} judge enabled." if judge else "LLM judge disabled.", flush=True)
    # GRPO settings can live in a dedicated section; fall back to PPO's common
    # run controls to make this directly usable with the existing config.
    grpo_overrides = config.get("grpo", {})
    cfg = {**config.get("ppo", {}), **grpo_overrides}
    cfg.setdefault("group_size", 4)
    cfg.setdefault("updates_per_episode", cfg.get("updates_per_group", cfg.get("ppo_epochs", 1)))
    # Do not inherit PPO's output path when no GRPO-specific path is set.
    if "output_dir" not in grpo_overrides:
        cfg["output_dir"] = "artifacts/grpo"
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using CUDA: {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print("Using CPU (CUDA is unavailable to PyTorch)", flush=True)
    checkpoint_path = root / config["training"]["output_dir"] / "gat_checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing {checkpoint_path}; run `python scripts/train.py` first")

    snapshot_path = config["kg"].get("snapshot_file")
    if snapshot_path:
        kg = load_kg_snapshot(root / snapshot_path)
        print(f"Loaded KG snapshot from {root / snapshot_path}", flush=True)
    else:
        kg = load_kg()
        print("Loaded KG from Neo4j", flush=True)
    raw_dir = root / config["data"]["raw_dir"]
    groups = chronological_groups(load_interactions(raw_dir / config["data"]["interactions_file"]))
    train_learners = {row["learner_id"] for row in read_jsonl(
        raw_dir / config["data"]["train_states_file"])}
    gat = build_gat(config, device, checkpoint_path)
    tokenizer, qwen = load_qwen(config["qwen"]["model_name"], device=device,
                                lora=config["qwen"].get("lora"))
    policy = GraphQwenPolicy(gat, qwen, tokenizer,
                             generation=config["qwen"].get("generation", {})).to(device)
    policy.freeze_gat()
    optimizer = make_optimizer(policy, cfg["learning_rate"], cfg.get("weight_decay", 0.01))
    simulator = LearnerSimulator(kg, config["simulator"], seed=config["simulator"]["seed"],
                                 state_config=config["features"])
    candidate_simulator = LearnerSimulator(
        kg, config["simulator"], seed=config["simulator"]["seed"],
        state_config=config["features"])
    reset_gpu_memory_peak(device)
    print(format_gpu_memory(gpu_memory_snapshot(device)), flush=True)
    output_dir = root / cfg["output_dir"]
    metrics = []

    updates_per_episode = int(cfg["updates_per_episode"])
    for episode in range(cfg["episodes"]):
        reset_gpu_memory_peak(device)
        started = time.perf_counter()
        print(f"Episode {episode + 1}/{cfg['episodes']}: choosing learner state...", flush=True)
        initial_state, initial_history = choose_start(
            groups, train_learners, config["ppo"]["seed"] + episode, config, kg)
        episode_seed = cfg["seed"] + episode
        current_state = simulator.reset(initial_state, initial_history, seed=episode_seed)
        current_history = simulator.history
        target = initial_state["current_concept_id"]
        mastery_start = float(initial_state["current_mastery"])
        candidate_groups, transitions = [], []

        # Compare candidates at each state, then follow one policy sample for
        # the next turn so GRPO produces the same kind of sequential episode as PPO.
        for turn in range(int(cfg["episode_steps"])):
            print(f"Episode {episode + 1}/{cfg['episodes']}: turn "
                  f"{turn + 1}/{cfg['episode_steps']}, sampling "
                  f"{cfg['group_size']} candidates...", flush=True)

            def report_candidate(candidate, total, status):
                print(f"Episode {episode + 1}/{cfg['episodes']}: turn {turn + 1}, "
                      f"candidate {candidate}/{total} {status}.", flush=True)

            group = collect_group(
                policy, candidate_simulator, kg, current_state, current_history,
                config, device, int(cfg["group_size"]), episode_seed + turn,
                progress=report_candidate, judge=judge)
            candidate_groups.append(group)

            # Candidate zero is an ordinary policy sample. Commit it to the
            # episode simulator, whose RNG continues across the five turns.
            chosen = group[0]
            next_state, reward, _done, info = simulator.step(
                chosen["action"], chosen["response"], target_concept_id=target)
            simulator_reward = float(reward)
            judge_reward = float(chosen["judge_reward"])
            training_reward = simulator_reward + judge_reward
            info.update({"simulator_reward": simulator_reward,
                         "judge_scores": chosen["judge_scores"],
                         "judge_reward": judge_reward,
                         "training_reward": training_reward})
            transitions.append({"action": chosen["action"], "response": chosen["response"],
                                "reward": simulator_reward,
                                "training_reward": training_reward,
                                "judge_reward": judge_reward,
                                "judge_scores": chosen["judge_scores"],
                                "info": info})
            current_state = next_state
            current_history = simulator.history

        flat_group = [candidate for group in candidate_groups for candidate in group]
        print(f"Episode {episode + 1}/{cfg['episodes']}: rollout complete; "
              f"running {updates_per_episode} GRPO updates...", flush=True)
        updates = []
        for update_index in range(updates_per_episode):
            print(f"Episode {episode + 1}/{cfg['episodes']}: "
                  f"GRPO update {update_index + 1}/{updates_per_episode}...", flush=True)
            updates.append(update_group(
                policy, optimizer, flat_group, cfg["clip_range"],
                cfg.get("kl_coefficient", 0.02), cfg["max_grad_norm"]))

        action_counts = {action: sum(item["action"] == action for item in transitions)
                         for action in ("Quiz", "Practice", "Hint", "Feedback", "Example")}
        memory = gpu_memory_snapshot(device)
        record = {
            "episode": episode + 1,
            "start": describe_start(initial_state, initial_history),
            "gpu_memory": memory,
            "total_reward": sum(item["reward"] for item in transitions),
            "total_training_reward": sum(item["training_reward"] for item in transitions),
            "total_judge_reward": sum(item["judge_reward"] for item in transitions),
            "mastery_start": mastery_start,
            "mastery_end": float(transitions[-1]["info"]["mastery_after"]),
            "action_counts": action_counts,
            "transitions": [item["info"] for item in transitions],
            "candidate_groups": [{
                "rewards": [x["reward"] for x in group],
                "simulator_rewards": [x["simulator_reward"] for x in group],
                "judge_rewards": [x["judge_reward"] for x in group],
                "advantages": [x["advantage"] for x in group],
                "candidates": [{"action": x["action"], "response": x["response"],
                                "info": x["info"]} for x in group],
            } for group in candidate_groups],
            "updates": updates,
        }
        metrics.append(record)
        save_progress(output_dir, episode + 1, metrics, policy, tokenizer, config)
        print(f"Episode {episode + 1}/{cfg['episodes']} complete; "
              f"reward={record['total_reward']:.4f}; "
              f"{format_gpu_memory(memory)}; "
              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
    print(f"All episodes complete. Latest GRPO results are saved in {output_dir}")


if __name__ == "__main__":
    main()
