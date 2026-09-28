import unittest
from pathlib import Path
from kg_fixture import make_kg
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_states


class StateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        self.kg = make_kg()

    def test_real_state_build_is_chronological_and_action_free(self):
        interactions = load_interactions(self.root / "data/raw/interactions.jsonl")
        states = build_states(interactions[:3], kg=self.kg)
        self.assertEqual([s["interaction_order"] for s in states], [1, 2, 3])
        self.assertEqual(states[-1]["history_length"], 3)
        self.assertNotIn("action", states[-1]); self.assertNotIn("prompt", states[-1])

    def test_prerequisite_state_uses_only_observed_history(self):
        interactions = load_interactions(self.root / "data/raw/interactions.jsonl")
        # Find a real example with a prerequisite concept observed earlier.
        learner_events = [e for e in interactions if e["learner_id"] == "learner_001"]
        target_i = next(i for i, e in enumerate(learner_events) if e["concept_id"] == "function_definition")
        state = build_states(learner_events[:target_i + 1], kg=self.kg)[-1]
        self.assertIn("variables", state["prerequisite_mastery"])
        # Prerequisites not observed in this learner prefix get the configured default.
        self.assertEqual(state["prerequisite_mastery"]["variables"], 0.0)


if __name__ == "__main__": unittest.main()
