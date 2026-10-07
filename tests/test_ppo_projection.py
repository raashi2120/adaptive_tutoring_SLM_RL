import io
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch import nn

from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.policy import GraphQwenPolicy, load_frozen_gat_checkpoint
from adaptive_tutor.training.ppo import make_ppo_optimizer, ppo_update


class FakeTokenizer:
    eos_token_id = 127

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(i) for i in token_ids if i != self.eos_token_id)


class FakeQwen(nn.Module):
    def __init__(self, hidden=12, vocab=128):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = nn.Embedding(vocab, hidden)
        self.reference_adapter = nn.Linear(hidden, hidden)
        self.adapter = nn.Linear(hidden, hidden)
        for parameter in self.reference_adapter.parameters():
            parameter.requires_grad_(False)
        self.adapters_enabled = True
        self.lm_head = nn.Linear(hidden, vocab)
        with torch.no_grad():
            self.lm_head.bias[127] = -10.0

    def get_input_embeddings(self):
        return self.embedding

    def disable_adapter(self):
        return self._disabled_adapter()

    @contextmanager
    def _disabled_adapter(self):
        previous = self.adapters_enabled
        self.adapters_enabled = False
        try:
            yield
        finally:
            self.adapters_enabled = previous

    def forward(self, inputs_embeds, attention_mask=None):
        positions = torch.arange(1, inputs_embeds.shape[1] + 1,
                                dtype=inputs_embeds.dtype,
                                device=inputs_embeds.device).view(1, -1, 1)
        causal_context = inputs_embeds.cumsum(dim=1) / positions
        hidden = self.reference_adapter(causal_context)
        if self.adapters_enabled:
            hidden = hidden + self.adapter(causal_context)
        hidden = torch.tanh(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


class PPOProjectionTests(unittest.TestCase):
    def make_policy(self):
        gat = GATEncoder(3, hidden_dim=4, output_dim=5, num_layers=1,
                         num_heads=1, dropout=0.0)
        return GraphQwenPolicy(gat, FakeQwen(), FakeTokenizer(),
                               generation={"temperature": 1.0, "max_new_tokens": 3})

    def test_generated_action_response_ppo_updates_projection_and_qwen(self):
        torch.manual_seed(5)
        policy = self.make_policy()
        optimizer = make_ppo_optimizer(policy, learning_rate=0.01)
        graph = torch.randn(1, 5)
        state = {"current_concept_id": "c1", "current_skill_id": "s1",
                 "current_mastery": 0.3, "recent_interactions": []}
        transition = policy.sample(graph, state)
        self.assertIn(transition["action"], {"Quiz", "Practice", "Hint", "Feedback", "Example"})
        self.assertIsInstance(transition["response"], str)
        transition.update({"reward": 0.2, "done": True})
        before_projection = [p.detach().clone() for p in policy.projection.parameters()]
        before_qwen = [p.detach().clone() for p in policy.qwen.adapter.parameters()]

        metrics = ppo_update(policy, optimizer, [transition], [1.0],
                             [transition["old_value"] + 1.0])

        self.assertIn("loss", metrics)
        self.assertIn("reference_kl", metrics)
        self.assertGreaterEqual(float(metrics["reference_kl"]), 0.0)
        self.assertTrue(all(not p.requires_grad for p in policy.gat.parameters()))
        self.assertTrue(all(p.requires_grad for p in policy.projection.parameters()))
        optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertTrue(all(id(p) in optimizer_ids for p in policy.projection.parameters()))
        self.assertTrue(all(id(p) in optimizer_ids for p in policy.qwen.adapter.parameters()))
        self.assertFalse(any(id(p) in optimizer_ids for p in policy.gat.parameters()))
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0
                            for p in policy.projection.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in policy.qwen.adapter.parameters()))
        self.assertTrue(any(not torch.equal(old, new) for old, new in
                            zip(before_projection, policy.projection.parameters())))
        self.assertTrue(any(not torch.equal(old, new) for old, new in
                            zip(before_qwen, policy.qwen.adapter.parameters())))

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
