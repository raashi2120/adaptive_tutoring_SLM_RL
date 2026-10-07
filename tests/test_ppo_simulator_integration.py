import unittest
from pathlib import Path

import torch

from kg_fixture import make_kg
from adaptive_tutor.env.learner_simulator import LearnerSimulator
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_states
from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.policy import GraphQwenPolicy
from adaptive_tutor.training.rollouts import collect_episode
from test_ppo_projection import FakeQwen, FakeTokenizer


class PPOEnvironmentIntegrationTests(unittest.TestCase):
    def test_multiple_policy_turns_use_simulator_next_state_and_mastery_rewards(self):
        root = Path(__file__).resolve().parents[1]
        kg = make_kg()
        interactions = load_interactions(root / "data/raw/interactions.jsonl")
        history = [e for e in interactions if e["learner_id"] == "learner_001"][:3]
        state = build_states(history, kg=kg)[-1]
        policy = GraphQwenPolicy(
            GATEncoder(16, hidden_dim=4, output_dim=5, num_layers=1, num_heads=1, dropout=0),
            FakeQwen(), FakeTokenizer(), generation={"max_new_tokens": 2, "temperature": 1.0})
        config = {
            "features": {"recent_window": 5, "mastery_default": 0.0,
                         "response_time_scale_seconds": 120.0},
            "kg": {"local_hops": 1},
            "simulator": {
                "seed": 3, "quiz_difficulty": 0.5, "difficulty_scale": 5.0,
                "action_effects": {"Quiz": .6, "Practice": .7, "Hint": .5,
                                   "Feedback": .6, "Example": .65},
                "learner_response": {"beta_mastery": 2, "beta_effect": 1,
                                     "beta_difficulty": 1, "bias": 0},
                "mastery_update": {"alpha": .2, "correct_gain": 1,
                                   "incorrect_gain": .25},
            },
            "ppo": {"episode_steps": 2, "gamma": .99, "gae_lambda": .95},
        }
        simulator = LearnerSimulator(kg, config["simulator"], seed=3,
                                     state_config=config["features"])

        transitions, advantages, returns, logs = collect_episode(
            policy, simulator, kg, state, history, config, torch.device("cpu"), 12)

        self.assertEqual(len(transitions), 2)
        self.assertEqual(len(advantages), 2)
        self.assertEqual(len(returns), 2)
        self.assertTrue(all(item["action"] in {"Quiz", "Practice", "Hint", "Feedback", "Example"}
                            for item in transitions))
        self.assertTrue(all(item["target_concept_id"] == state["current_concept_id"]
                            for item in logs))
        self.assertAlmostEqual(sum(item["reward"] for item in logs),
                               logs[-1]["mastery_after"] - logs[0]["mastery_before"])


if __name__ == "__main__":
    unittest.main()
