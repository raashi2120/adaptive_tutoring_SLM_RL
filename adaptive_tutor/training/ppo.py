"""PPO policy updates for graph-conditioned Qwen tutoring actions."""
import torch


def clipped_policy_loss(policy, graph_representations, actions, old_log_probs,
                        advantages, clip_range=0.2):
    distribution = policy.action_distribution(graph_representations)
    new_log_probs = distribution.log_prob(actions)
    ratio = (new_log_probs - old_log_probs).exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def make_ppo_optimizer(policy, learning_rate=1e-5):
    """Optimize projection plus explicitly trainable Qwen/PEFT parameters."""
    for parameter in policy.projection.parameters():
        parameter.requires_grad_(True)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not any(p is q for p in trainable for q in policy.projection.parameters()):
        raise RuntimeError("Projection parameters are missing from PPO trainables")
    return torch.optim.AdamW(trainable, lr=learning_rate)


def ppo_update(policy, optimizer, graph_representations, actions, old_log_probs,
               advantages, clip_range=0.2):
    """Apply one clipped PPO policy-gradient update from interaction rewards."""
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    loss = clipped_policy_loss(policy, graph_representations, actions,
                               old_log_probs, advantages, clip_range)
    loss.backward()
    optimizer.step()
    return loss.detach()
