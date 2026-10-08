"""Autoregressive graph-conditioned Qwen tutoring policy."""
import json

import torch
from torch import nn

from adaptive_tutor.env.learner_simulator import ACTION_TYPES
from adaptive_tutor.models.state_projection import StateProjection


def load_frozen_gat_checkpoint(gat, checkpoint_path, map_location="cpu"):
    """Load the encoder from train_gat.fit and freeze it for PPO."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location,
                            weights_only=False)
    gat.load_state_dict(checkpoint["encoder"])
    gat.eval()
    for parameter in gat.parameters():
        parameter.requires_grad_(False)
    return gat


def learner_prompt(state, tokenizer):
    """Build Qwen-Instruct chat context for the current learner state."""
    context = {
        "target_concept": state.get("current_concept_id"),
        "skill": state.get("current_skill_id"),
        "mastery": state.get("current_mastery", 0.0),
        "recent_accuracy": state.get("recent_accuracy", 0.0),
        "learning_trend": state.get("learning_trend", "unknown"),
        "problem_difficulty": state.get("problem_difficulty", 0.0),
        "recent_interactions": state.get("recent_interactions", [])[-5:],
        # Exclude prior generated prose to avoid feeding responses back as prompt text.
        "recent_tutoring": [
            {key: item.get(key) for key in ("concept_id", "action", "quiz_outcome")}
            for item in state.get("recent_tutoring", [])[-5:]
        ],
    }
    messages = [
        {"role": "system", "content": (
            "You are an adaptive tutor. Select exactly one strategy from Quiz, Practice, "
            "Hint, Feedback, or Example, then provide a concise, useful tutoring response. "
            "Use the learner context. Do not repeat these instructions or the context JSON."
        )},
        {"role": "user", "content": json.dumps(
            context, ensure_ascii=False, separators=(",", ":"))},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)

class GraphQwenPolicy(nn.Module):
    """One autoregressive policy for both tutoring action and response text.

    Five action strings are scored as constrained language-model continuations;
    the selected action is followed by sampled response tokens. PPO scores both
    parts jointly. ``qwen`` may be PEFT/LoRA wrapped before construction.
    """

    def __init__(self, gat, qwen, tokenizer, projection=None, generation=None):
        super().__init__()
        self.gat = gat
        self.qwen = qwen
        self.tokenizer = tokenizer
        hidden_size = getattr(qwen.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = qwen.get_input_embeddings().weight.shape[-1]
        gat_dim = gat.layers[-1].out_dim
        self.projection = projection or StateProjection(gat_dim, output_dim=hidden_size)
        self.value_head = nn.Linear(gat_dim, 1)
        self.generation = generation or {}
        self.response_prefix_ids = self._encode("\nResponse:\n")
        self.action_token_ids = {action: self._encode(" " + action) for action in ACTION_TYPES}
        if any(not ids for ids in self.action_token_ids.values()):
            raise ValueError("Tokenizer produced an empty tutoring action encoding")
        self.freeze_gat()

    def _encode(self, text):
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return list(encoded)

    def _embedding(self, token_ids):
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        return self.qwen.get_input_embeddings()(ids).unsqueeze(0)

    @property
    def device(self):
        return self.projection.network.weight.device

    def freeze_gat(self):
        self.gat.eval()
        for parameter in self.gat.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.gat.eval()
        return self

    def graph_representation(self, x, edge_index, current_index):
        with torch.no_grad():
            nodes = self.gat(x, edge_index)
            if isinstance(current_index, torch.Tensor):
                current_index = int(current_index.item())
            return nodes[current_index].unsqueeze(0)

    def _context(self, graph_representation, prompt):
        graph_representation = graph_representation.to(self.device)
        graph_token = self.projection(graph_representation).unsqueeze(1)
        prompt_ids = self._encode(prompt)
        prompt_embeddings = self._embedding(prompt_ids)
        graph_token = graph_token.to(prompt_embeddings.dtype)
        embeddings = torch.cat((graph_token, prompt_embeddings), dim=1)
        attention = torch.ones(embeddings.shape[:2], dtype=torch.long, device=self.device)
        return embeddings, attention

    def _next_logits(self, embeddings, attention):
        return self.qwen(inputs_embeds=embeddings, attention_mask=attention).logits[:, -1, :]

    def action_log_probs(self, graph_representation, prompt):
        """Return a five-way action distribution derived from Qwen token scores."""
        context, attention = self._context(graph_representation, prompt)
        token_embedding = self.qwen.get_input_embeddings()
        candidates = [self.action_token_ids[action] for action in ACTION_TYPES]
        max_prefix = max(len(candidate) - 1 for candidate in candidates)
        rows, masks = [], []
        for candidate in candidates:
            prefix_ids = candidate[:-1]
            row = torch.cat((context, self._embedding(prefix_ids)), dim=1) if prefix_ids else context
            padding = max_prefix - len(prefix_ids)
            if padding:
                row = torch.cat((row, row.new_zeros((1, padding, row.shape[-1]))), dim=1)
            rows.append(row)
            masks.append(torch.cat((attention,
                                    torch.ones((1, len(prefix_ids)), dtype=torch.long, device=self.device),
                                    torch.zeros((1, padding), dtype=torch.long, device=self.device)), dim=1))
        output = self.qwen(inputs_embeds=torch.cat(rows, dim=0),
                           attention_mask=torch.cat(masks, dim=0))
        token_log_probs = torch.log_softmax(output.logits, dim=-1)
        context_length = context.shape[1]
        scores = []
        for index, candidate in enumerate(candidates):
            positions = torch.arange(context_length - 1,
                                     context_length - 1 + len(candidate), device=self.device)
            targets = torch.tensor(candidate, dtype=torch.long, device=self.device)
            scores.append(token_log_probs[index, positions, targets].sum())
        return torch.log_softmax(torch.stack(scores), dim=0)

    def _response_log_probs(self, graph_representation, prompt, action, response_ids,
                            temperature=1.0):
        context, attention = self._context(graph_representation, prompt)
        fixed_ids = self.action_token_ids[action] + self.response_prefix_ids
        fixed_embeddings = self._embedding(fixed_ids)
        prefix = torch.cat((context, fixed_embeddings), dim=1)
        mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
        log_probs = []
        token_embedding = self.qwen.get_input_embeddings()
        for token_id in response_ids:
            logits = self._next_logits(prefix, mask) / temperature
            log_probs.append(torch.log_softmax(logits, dim=-1)[0, token_id])
            next_id = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
            prefix = torch.cat((prefix, token_embedding(next_id)), dim=1)
            mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
        return torch.stack(log_probs) if log_probs else context.new_empty((0,))

    def value(self, graph_representation):
        return self.value_head(graph_representation.to(self.device)).squeeze(-1)

    @torch.no_grad()
    def sample(self, graph_representation, state, seed=None):
        """Sample a strategy and response from Qwen and retain PPO log probs."""
        prompt = learner_prompt(state, self.tokenizer)
        action_log_probs = self.action_log_probs(graph_representation, prompt)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed))
        action_index = torch.multinomial(action_log_probs.exp(), 1,
                                         generator=generator).squeeze(0)
        action = ACTION_TYPES[int(action_index.item())]
        old_action_log_prob = action_log_probs[action_index]

        context, attention = self._context(graph_representation, prompt)
        fixed_ids = self.action_token_ids[action] + self.response_prefix_ids
        prefix = torch.cat((context, self._embedding(fixed_ids)), dim=1)
        mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
        temperature = float(self.generation.get("temperature", 1.0))
        max_tokens = int(self.generation.get("max_new_tokens", 96))
        eos_id = self.tokenizer.eos_token_id
        response_ids, response_log_probs = [], []
        try:
            output = self.qwen(inputs_embeds=prefix, attention_mask=mask, use_cache=True)
            past = getattr(output, "past_key_values", None)
        except TypeError:
            output = self.qwen(inputs_embeds=prefix, attention_mask=mask)
            past = None
        logits = output.logits[:, -1, :] / temperature
        for _ in range(max_tokens):
            token_log_probs = torch.log_softmax(logits, dim=-1)
            token = torch.multinomial(token_log_probs.exp(), 1,
                                      generator=generator).squeeze(-1)
            token_id = int(token.item())
            response_ids.append(token_id)
            response_log_probs.append(token_log_probs[0, token_id])
            next_id = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
            if eos_id is not None and token_id == eos_id:
                break
            if past is not None:
                mask = torch.cat((mask, torch.ones((1, 1), dtype=torch.long, device=self.device)), dim=1)
                output = self.qwen(input_ids=next_id, attention_mask=mask,
                                   past_key_values=past, use_cache=True)
                past = getattr(output, "past_key_values", None)
                logits = output.logits[:, -1, :] / temperature
            else:
                prefix = torch.cat((prefix, self.qwen.get_input_embeddings()(next_id)), dim=1)
                mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
                logits = self._next_logits(prefix, mask) / temperature

        response = self.tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        value = self.value(graph_representation).squeeze(0)
        return {
            "prompt": prompt,
            "action": action,
            "response": response,
            "generated_sequence": f"{action}\nResponse:\n{response}",
            "response_token_ids": response_ids,
            "old_action_log_prob": float(old_action_log_prob.item()),
            "old_response_log_probs": [float(value.item()) for value in response_log_probs],
            "old_value": float(value.item()),
            "graph_representation": graph_representation.detach().cpu(),
            "seed": seed,
        }

    def evaluate_transition(self, transition):
        graph = transition["graph_representation"].to(self.device)
        action_log_probs = self.action_log_probs(graph, transition["prompt"])
        action_index = ACTION_TYPES.index(transition["action"])
        response_ids = transition["response_token_ids"]
        if response_ids:
            temperature = float(self.generation.get("temperature", 1.0))
            token_logits = self._response_logits(graph, transition["prompt"],
                                                 transition["action"], response_ids)
            response_distribution_log_probs = torch.log_softmax(token_logits / temperature, dim=-1)
            response_log_probs = response_distribution_log_probs.gather(
                1, torch.tensor(response_ids, dtype=torch.long, device=self.device).unsqueeze(1)).squeeze(1)
        else:
            response_log_probs = graph.new_empty((0,))
            response_distribution_log_probs = graph.new_empty((0, 0))
        return (action_log_probs[action_index], response_log_probs,
                self.value(graph).squeeze(0), action_log_probs,
                response_distribution_log_probs)

    def _response_logits(self, graph, prompt, action, response_ids):
        context, attention = self._context(graph, prompt)
        fixed_ids = self.action_token_ids[action] + self.response_prefix_ids
        prefix = torch.cat((context, self._embedding(fixed_ids)), dim=1)
        response_inputs = response_ids[:-1]
        if response_inputs:
            prefix = torch.cat((prefix, self._embedding(response_inputs)), dim=1)
        mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
        output = self.qwen(inputs_embeds=prefix, attention_mask=mask)
        first_prediction = context.shape[1] + len(fixed_ids) - 1
        return output.logits[0, first_prediction:first_prediction + len(response_ids)]

    @torch.no_grad()
    def reference_transition(self, transition):
        """Get base-Qwen action/token distributions with the LoRA adapter disabled."""
        disable_adapter = getattr(self.qwen, "disable_adapter", None)
        if disable_adapter is None:
            raise RuntimeError("PPO KL regularization requires a PEFT model with a frozen base reference")
        graph = transition["graph_representation"].to(self.device)
        with disable_adapter():
            action_log_probs = self.action_log_probs(graph, transition["prompt"])
            response_ids = transition["response_token_ids"]
            if response_ids:
                logits = self._response_logits(graph, transition["prompt"],
                                               transition["action"], response_ids)
                temperature = float(self.generation.get("temperature", 1.0))
                response_log_probs = torch.log_softmax(logits / temperature, dim=-1)
            else:
                response_log_probs = graph.new_empty((0, 0))
        return action_log_probs, response_log_probs
