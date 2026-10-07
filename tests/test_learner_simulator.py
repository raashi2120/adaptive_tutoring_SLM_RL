import unittest
from pathlib import Path

from kg_fixture import make_kg
from adaptive_tutor.env.learner_simulator import LearnerSimulator
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_states


class LearnerSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.kg = make_kg()
        interactions = load_interactions(root / "data/raw/interactions.jsonl")
        cls.history = [e for e in interactions if e["learner_id"] == "learner_001"][:3]
        cls.state = build_states(cls.history, kg=cls.kg)[-1]
        cls.config = {
            "seed": 17,
            "quiz_difficulty": 0.5,
            "difficulty_scale": 5.0,
            "action_effects": {"Quiz": 0.6, "Practice": 0.7, "Hint": 0.5,
                               "Feedback": 0.6, "Example": 0.65},
            "learner_response": {"beta_mastery": 2.0, "beta_effect": 1.0,
                                 "beta_difficulty": 1.0, "bias": 0.0},
            "mastery_update": {"alpha": 0.2, "correct_gain": 1.0,
                               "incorrect_gain": 0.25},
        }

    def make_simulator(self, seed=17, config=None):
        return LearnerSimulator(self.kg, config or self.config, seed=seed,
                                state_config={"recent_window": 5, "mastery_default": 0.0})

    def test_reward_is_exact_same_concept_mastery_delta_and_state_advances(self):
        simulator = self.make_simulator()
        simulator.reset(self.state, self.history)
        next_state, reward, done, info = simulator.step("Hint", "Try the denominator first.")
        self.assertFalse(done)
        self.assertEqual(info["target_concept_id"], self.state["current_concept_id"])
        self.assertEqual(next_state["current_concept_id"], self.state["current_concept_id"])
        self.assertAlmostEqual(reward, info["mastery_after"] - info["mastery_before"])
        self.assertAlmostEqual(next_state["current_mastery"], info["mastery_after"])
        self.assertEqual(info["response"], "Try the denominator first.")
        self.assertEqual(next_state["recent_tutoring"][-1]["action"], "Hint")
        self.assertEqual(next_state["recent_tutoring"][-1]["response"],
                         "Try the denominator first.")
        self.assertIn("probability_correct", info)
        self.assertIn("quiz_outcome", info)

    def test_seed_reproduces_stochastic_quiz_and_response_text_is_not_scored(self):
        left = self.make_simulator(seed=100)
        right = self.make_simulator(seed=100)
        left.reset(self.state, self.history)
        right.reset(self.state, self.history)
        _, reward_a, _, info_a = left.step("Example", "A well written worked example.")
        _, reward_b, _, info_b = right.step("Example", "Intentionally different text.")
        self.assertEqual(info_a["quiz_outcome"], info_b["quiz_outcome"])
        self.assertAlmostEqual(reward_a, reward_b)
        self.assertEqual(info_b["response"], "Intentionally different text.")

    def test_identical_state_and_action_can_produce_different_quiz_outcomes(self):
        outcomes = set()
        for seed in range(32):
            simulator = self.make_simulator(seed=seed)
            simulator.reset(self.state, self.history)
            _, _, _, info = simulator.step("Hint", "Try this clue.")
            outcomes.add(info["quiz_outcome"])
        self.assertEqual(outcomes, {0, 1})

    def test_correct_assessment_increases_mastery_more_than_incorrect(self):
        correct_config = {**self.config,
                          "learner_response": {"beta_mastery": 1000.0, "beta_effect": 0.0,
                                               "beta_difficulty": 0.0, "bias": 0.0}}
        incorrect_config = {**self.config,
                            "learner_response": {"beta_mastery": -1000.0, "beta_effect": 0.0,
                                                 "beta_difficulty": 0.0, "bias": 0.0}}
        correct_sim = self.make_simulator(config=correct_config)
        incorrect_sim = self.make_simulator(config=incorrect_config)
        correct_sim.reset(self.state, self.history)
        incorrect_sim.reset(self.state, self.history)
        _, correct_reward, _, correct_info = correct_sim.step("Practice", "Practice response")
        _, incorrect_reward, _, incorrect_info = incorrect_sim.step("Practice", "Practice response")
        self.assertEqual(correct_info["quiz_outcome"], 1)
        self.assertEqual(incorrect_info["quiz_outcome"], 0)
        self.assertGreater(correct_reward, incorrect_reward)

    def test_mastery_stays_bounded_and_action_is_validated(self):
        simulator = self.make_simulator()
        simulator.reset(self.state, self.history)
        for _ in range(20):
            next_state, _, _, _ = simulator.step("Example", "Worked example")
        self.assertLessEqual(next_state["current_mastery"], 1.0)
        self.assertGreaterEqual(next_state["current_mastery"], 0.0)
        with self.assertRaises(ValueError):
            simulator.step("Review Prerequisite", "Review")


if __name__ == "__main__":
    unittest.main()
