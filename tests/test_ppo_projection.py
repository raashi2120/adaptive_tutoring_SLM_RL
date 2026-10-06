import io
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.policy import GraphQwenPolicy, load_frozen_gat_checkpoint
from adaptive_tutor.training.ppo import clipped_policy_loss, make_ppo_optimizer


class FakeQwen(nn.Module):
    def __init__(self, hidden=12, vocab=9):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = nn.Embedding(vocab, hidden)
        self.adapter = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask=None):
        hidden = torch.tanh(self.adapter(inputs_embeds))
        return SimpleNamespace(logits=self.lm_head(hidden))


class PPOProjectionTests(unittest.TestCase):
    def make_policy(self):
        gat = GATEncoder(3, hidden_dim=4, output_dim=5, num_layers=1, num_heads=1)
        policy = GraphQwenPolicy(gat, FakeQwen())
        return policy

    def test_policy_gradient_updates_projector_and_freezes_gat(self):
        policy = self.make_policy()
        optimizer = make_ppo_optimizer(policy, learning_rate=0.05)
        reps = torch.randn(4, 5)
        distribution = policy.action_distribution(reps)
        actions = distribution.sample()
        old_log_probs = distribution.log_prob(actions).detach()
        advantages = torch.tensor([1.0, -1.0, 0.5, -0.5])
        before = [p.detach().clone() for p in policy.projection.parameters()]

        loss = clipped_policy_loss(policy, reps, actions, old_log_probs, advantages)
        loss.backward()

        self.assertTrue(all(not p.requires_grad for p in policy.gat.parameters()))
        self.assertTrue(all(p.requires_grad for p in policy.projection.parameters()))
        opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertTrue(all(id(p) in opt_ids for p in policy.projection.parameters()))
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0
                            for p in policy.projection.parameters()))
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in
                            zip(before, policy.projection.parameters())))

    def test_pretrained_gat_checkpoint_is_loaded_then_frozen(self):
        source = self.make_policy().gat
        checkpoint = io.BytesIO()
        torch.save({"encoder": source.state_dict()}, checkpoint)
        checkpoint.seek(0)
        target = self.make_policy().gat
        load_frozen_gat_checkpoint(target, checkpoint)
        for expected, actual in zip(source.parameters(), target.parameters()):
            self.assertTrue(torch.equal(expected, actual))
            self.assertFalse(actual.requires_grad)


if __name__ == "__main__":
    unittest.main()
