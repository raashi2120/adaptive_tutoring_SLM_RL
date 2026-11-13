"""Seedable stochastic learner environment for PPO policy development."""
from copy import deepcopy
import math
import random

from adaptive_tutor.learner.state_builder import state_from_prefix


ACTION_TYPES = ("Quiz", "Practice", "Hint", "Feedback", "Example")


class LearnerSimulator:
    """Simulate assessment outcomes and mastery changes after tutoring turns.

    The SLM supplies both the action and response. The response is retained in
    transition metadata but is not quality-scored in this initial environment.
    """

    def __init__(self, kg, config=None, seed=None, state_config=None):
        self.kg = kg
        self.config = config or {}
        self.state_config = state_config or {}
        self.rng = random.Random(seed if seed is not None else self.config.get("seed", 42))
        self._mastery = {}
        self._history = []
        self._state = None
        self._target_concept = None
        self._learner_id = None
        self._turn = 0
        self._tutoring_history = []

    def reset(self, state, history, target_concept_id=None, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self._state = deepcopy(state)
        self._history = [deepcopy(event) for event in history]
        self._learner_id = state["learner_id"]
        self._target_concept = target_concept_id or state["current_concept_id"]
        if self._target_concept not in self.kg.concepts:
            raise ValueError(f"Unknown target concept: {self._target_concept}")
        self._turn = 0
        self._tutoring_history = deepcopy(state.get("recent_tutoring", []))
        self._mastery = {concept: float(self.config.get("default_mastery", 0.0))
                         for concept in self.kg.concepts}
        for event in self._history:
            self._mastery[event["concept_id"]] = float(event["updated_concept_mastery"])
        self._mastery[self._target_concept] = float(
            state.get("current_mastery", self._mastery[self._target_concept]))
        if state["current_concept_id"] != self._target_concept:
            raise ValueError("Initial state and target_concept_id must refer to the same concept")
        self._state["concept_mastery"] = dict(self._mastery)
        return deepcopy(self._state)

    def _action_effect(self, action):
        effects = self.config.get("action_effects", {})
        value = effects.get(action, effects.get(action.lower()))
        if value is None:
            raise ValueError(f"No configured learning effect for action {action!r}")
        return float(value)

    def _intervention_effect(self, action, response):
        """Extension point for future response-quality-aware effect modeling."""
        del response  # Passed through, intentionally not scored in the initial simulator.
        return self._action_effect(action)

    @staticmethod
    def _sigmoid(value):
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def _quiz_probability(self, mastery, effect, difficulty):
        model = self.config.get("learner_response", {})
        logit = (float(model.get("beta_mastery", 2.0)) * mastery
                 + float(model.get("beta_effect", 1.0)) * effect
                 - float(model.get("beta_difficulty", 1.0)) * difficulty
                 + float(model.get("bias", 0.0)))
        return self._sigmoid(logit)

    def _update_mastery(self, mastery, effect, correct):
        update = self.config.get("mastery_update", {})
        alpha = float(update.get("alpha", 0.2))
        outcome_gain = float(update.get("correct_gain", 1.0) if correct
                             else update.get("incorrect_gain", -0.25))
        # Interventions create a learning opportunity; correct assessment
        # demonstrates more of that learning than an incorrect assessment.
        change = alpha * effect * outcome_gain * (1.0 - mastery)
        return max(0.0, min(1.0, mastery + change))

    def step(self, action, response, target_concept_id=None):
        if self._state is None:
            raise RuntimeError("Call reset() before step()")
        action = str(action).strip().title()
        if action not in ACTION_TYPES:
            raise ValueError(f"Unsupported tutoring action {action!r}; expected one of {ACTION_TYPES}")
        target = target_concept_id or self._target_concept
        if target != self._target_concept or self._state["current_concept_id"] != target:
            raise ValueError("Tutoring action and post-action quiz must target the same concept")

        mastery_before = float(self._mastery[target])
        effect = self._intervention_effect(action, response)
        difficulty = float(self.config.get("quiz_difficulty", 0.5))
        if not 0.0 <= difficulty <= 1.0:
            raise ValueError("quiz_difficulty must be normalized to [0, 1]")
        probability = self._quiz_probability(mastery_before, effect, difficulty)
        correct = int(self.rng.random() < probability)
        mastery_after = self._update_mastery(mastery_before, effect, bool(correct))
        # Reward is the mastery change. A negative incorrect_gain lowers
        # mastery after a wrong answer and therefore produces a negative reward.
        reward = mastery_after - mastery_before
        self._mastery[target] = mastery_after
        self._turn += 1

        problems = sorted(p for p, concept in self.kg.problem_concept.items() if concept == target)
        problem_id = problems[self.rng.randrange(len(problems))] if problems else self._state["current_problem_id"]
        difficulty_scale = float(self.config.get("difficulty_scale", 5.0))
        previous_attempts = sum(event["concept_id"] == target for event in self._history)
        event = {
            "learner_id": self._learner_id,
            "interaction_id": f"sim-{self._learner_id}-{self._turn}",
            "problem_id": problem_id,
            "concept_id": target,
            "skill_id": self.kg.concept_skill.get(target, self._state["current_skill_id"]),
            "problem_difficulty": difficulty * difficulty_scale,
            "question_type": "simulated_post_action_quiz",
            "correctness": correct,
            "response_time": float(self.config.get("simulated_response_time_seconds", 60.0)),
            "attempt_number": previous_attempts + 1,
            "interaction_order": len(self._history) + 1,
            "previous_concept_mastery": mastery_before,
            "updated_concept_mastery": mastery_after,
        }
        self._history.append(event)
        features = self.state_config
        self._state = state_from_prefix(
            self._learner_id,
            self._history,
            event,
            features.get("recent_window", 5),
            features.get("mastery_default", 0.0),
            self.kg,
        )
        self._state["concept_mastery"] = dict(self._mastery)
        self._tutoring_history.append({"concept_id": target, "action": action,
                                       "response": response, "quiz_outcome": correct})
        self._state["recent_tutoring"] = deepcopy(self._tutoring_history[-5:])

        info = {
            "mastery_before": mastery_before,
            "action": action,
            "quiz_difficulty": difficulty,
            "probability_correct": probability,
            "quiz_outcome": correct,
            "mastery_after": mastery_after,
            "reward": reward,
            "response": response,
            "target_concept_id": target,
        }
        return deepcopy(self._state), reward, False, info

    @property
    def history(self):
        return deepcopy(self._history)
