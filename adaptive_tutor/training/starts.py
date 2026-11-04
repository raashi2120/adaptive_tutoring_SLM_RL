"""Deterministic learner-history starts shared by PPO and GRPO."""
import random

from adaptive_tutor.learner.state_builder import state_from_prefix


def choose_start(groups, allowed_learners, seed, config, kg):
    """Choose a reproducible training learner and history prefix for one episode."""
    candidates = sorted(learner for learner in allowed_learners if groups.get(learner))
    if not candidates:
        raise ValueError("Training split has no learners with interaction history")

    rng = random.Random(seed)
    learner = rng.choice(candidates)
    events = groups[learner]
    history = events[:rng.randrange(1, len(events) + 1)]
    state = state_from_prefix(
        learner, history, history[-1], config["features"]["recent_window"],
        config["features"]["mastery_default"], kg)
    return state, history


def describe_start(state, history):
    """Return compact identifiers that let two training runs be compared."""
    return {
        "learner_id": state["learner_id"],
        "history_length": len(history),
        "interaction_ids": [event["interaction_id"] for event in history],
    }
