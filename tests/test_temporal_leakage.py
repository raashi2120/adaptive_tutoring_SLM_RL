import unittest
from pathlib import Path
from adaptive_tutor.io import read_jsonl
from kg_fixture import make_kg
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_prediction_examples


class TemporalLeakageTests(unittest.TestCase):
    def test_next_label_does_not_enter_prefix_state(self):
        root = Path(__file__).resolve().parents[1]
        kg = make_kg()
        events = [e for e in load_interactions(root / "data/raw/interactions.jsonl") if e["learner_id"] == "learner_001"]
        splits = {"test": {"learner_001"}}
        a = build_prediction_examples(events, splits, kg=kg)["test"][0]
        changed = [dict(e) for e in events]
        changed[1]["correctness"] = 1 - changed[1]["correctness"]
        b = build_prediction_examples(changed, splits, kg=kg)["test"][0]
        self.assertEqual(a[0], b[0])  # event 2 is the target, only label changes
        self.assertNotEqual(a[2], b[2])


if __name__ == "__main__": unittest.main()
