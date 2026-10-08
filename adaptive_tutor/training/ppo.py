"""PPO objectives and optimizer for generated tutoring sequences."""
import torch
import torch.nn.functional as F


def compute_gae(transitions, gamma=0.99, gae_lambda=0.95, normalize=True):
    """Attach reward-to-go returns and GAE advantages to one trajectory."""
    advantages = [0.0] * len(transitions)
    gae = 0.0
    next_value = 0.0
    for index in range(len(transitions) - 1, -1, -1):
        item = transitions[index]
        done = float(item.get("done", index == len(transitions) - 1))
        delta = float(item["reward"]) + gamma * next_value * (1.0 - done) - float(item["old_value"])
        gae = delta + gamma * gae_lambda * (1.0 - done) * gae
        advantages[index] = gae
        next_value = float(item["old_value"])
    returns = [a + float(t["old_value"]) for a, t in zip(advantages, transitions)]
    if normalize and len(advantages) > 1:
        values = torch.tensor(advantages, dtype=torch.float32)
        values = (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-8)
        advantages = values.tolist()
    return advantages, returns


def make_ppo_optimizer(policy, learning_rate=1e-5, weight_decay=0.01):
    """Optimize projector, Qwen's configured trainables, and value head."""
    for parameter in policy.projection.parameters():
        parameter.requires_grad_(True)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not any(id(p) == id(q) for p in trainable for q in policy.projection.parameters()):
        raise RuntimeError("Projection parameters are missing from PPO trainables")
    if not any(id(p) == id(q) for p in trainable for q in policy.qwen.parameters()):
        raise RuntimeError("Qwen has no trainable parameters; configure LoRA before PPO")
    return torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)


def ppo_loss(policy, transitions, advantages, returns, clip_range=0.2,
             value_coefficient=0.5, entropy_coefficient=0.01,
             kl_coefficient=0.02):
    """Compute clipped policy loss over sampled action and response tokens."""
    action_losses, response_losses, value_losses, entropies, kl_penalties = [], [], [], [], []
    for transition, advantage, target_return in zip(transitions, advantages, returns):
        (new_action_log_prob, new_response_log_probs, new_value,
         action_distribution_log_probs, new_response_distribution_log_probs) = policy.evaluate_transition(transition)
        reference_action_log_probs, reference_response_log_probs = policy.reference_transition(transition)
        advantage_t = torch.as_tensor(advantage, dtype=new_value.dtype, device=new_value.device)
        old_action = torch.as_tensor(transition["old_action_log_prob"], dtype=new_value.dtype, device=new_value.device)
        action_ratio = (new_action_log_prob - old_action).exp()
        action_unclipped = action_ratio * advantage_t
        action_clipped = action_ratio.clamp(1 - clip_range, 1 + clip_range) * advantage_t
        action_losses.append(-torch.minimum(action_unclipped, action_clipped))

        old_response = torch.as_tensor(transition["old_response_log_probs"],
                                       dtype=new_value.dtype, device=new_value.device)
        if new_response_log_probs.numel():
            response_ratio = (new_response_log_probs - old_response).exp()
            response_unclipped = response_ratio * advantage_t
            response_clipped = response_ratio.clamp(1 - clip_range, 1 + clip_range) * advantage_t
            response_losses.append(-torch.minimum(response_unclipped, response_clipped).mean())

        target_t = torch.as_tensor(target_return, dtype=new_value.dtype, device=new_value.device)
        value_losses.append(F.mse_loss(new_value, target_t))
        entropy = -(action_distribution_log_probs.exp() * action_distribution_log_probs).sum()
        entropies.append(entropy)
        action_kl = (action_distribution_log_probs.exp()
                     * (action_distribution_log_probs - reference_action_log_probs)).sum()
        if new_response_log_probs.numel():
            response_kl = (new_response_distribution_log_probs.exp()
                           * (new_response_distribution_log_probs - reference_response_log_probs)).sum(dim=-1).mean()
        else:
            response_kl = action_kl.new_zeros(())
        kl_penalties.append(action_kl + response_kl)

    action_loss = torch.stack(action_losses).mean()
    response_loss = torch.stack(response_losses).mean() if response_losses else action_loss.new_zeros(())
    value_loss = torch.stack(value_losses).mean()
    entropy = torch.stack(entropies).mean()
    reference_kl = torch.stack(kl_penalties).mean()
    total = (action_loss + response_loss + value_coefficient * value_loss
             - entropy_coefficient * entropy + kl_coefficient * reference_kl)
    return total, {"policy_loss": (action_loss + response_loss).detach(),
                   "value_loss": value_loss.detach(), "action_entropy": entropy.detach(),
                   "reference_kl": reference_kl.detach()}


def ppo_update(policy, optimizer, transitions, advantages, returns, clip_range=0.2,
               value_coefficient=0.5, entropy_coefficient=0.01,
               kl_coefficient=0.02, max_grad_norm=1.0):
    policy.train()
    # Dropout must be disabled so the rollout and PPO recomputation use the same policy.
    policy.qwen.eval()
    optimizer.zero_grad(set_to_none=True)

    if not transitions:
        raise ValueError("PPO update requires at least one transition")
    if not (len(transitions) == len(advantages) == len(returns)):
        raise ValueError("Transitions, advantages, and returns must have equal lengths")

    # Backpropagate each transition immediately. This accumulates the same
    # mean-loss gradients as a single episode-wide backward pass, while freeing
    # each Qwen activation graph before building the next one.
    metric_sums = {}
    transition_scale = 1.0 / len(transitions)
    for transition, advantage, target_return in zip(transitions, advantages, returns):
        loss, transition_metrics = ppo_loss(
            policy, [transition], [advantage], [target_return], clip_range,
            value_coefficient, entropy_coefficient, kl_coefficient)
        (loss * transition_scale).backward()
        metric_sums["loss"] = metric_sums.get("loss", 0.0) + loss.detach() * transition_scale
        for key, value in transition_metrics.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + value / len(transitions)
        del loss, transition_metrics

    torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], max_grad_norm)
    optimizer.step()
    return metric_sums
