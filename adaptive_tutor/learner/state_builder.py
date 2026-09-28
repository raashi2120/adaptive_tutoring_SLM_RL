from .temporal_utils import chronological_groups


def _trend(values):
    if len(values) < 4: return "insufficient_data", 0.0
    recent = sum(values[-3:]) / 3
    previous = values[:-3][-3:]
    delta = recent - sum(previous) / len(previous)
    return ("improving" if delta > .1 else "declining" if delta < -.1 else "stable"), delta


def state_from_prefix(learner, history, current, recent_window=5, mastery_default=0.0, kg=None):
    if not history or history[-1] is not current: raise ValueError("history must end at current event")
    previous = history[:-1]
    prerequisites = kg.prerequisites(current["concept_id"]) if kg else []
    prereq_mastery = {p: next((float(e["updated_concept_mastery"]) for e in reversed(previous) if e["concept_id"] == p), float(mastery_default)) for p in prerequisites}
    recent = history[-recent_window:]
    concept_events = [e for e in history if e["concept_id"] == current["concept_id"]]
    trend, delta = _trend([int(e["correctness"]) for e in concept_events])
    return {"learner_id": learner, "interaction_order": current["interaction_order"],
            "current_problem_id": current["problem_id"], "current_concept_id": current["concept_id"], "current_skill_id": current["skill_id"],
            "problem_difficulty": current["problem_difficulty"], "question_type": current["question_type"],
            "current_mastery": float(current["updated_concept_mastery"]), "prerequisite_mastery": prereq_mastery,
            "recent_accuracy": sum(int(e["correctness"]) for e in recent) / len(recent),
            "recent_response_times": [float(e["response_time"]) for e in recent],
            "average_response_time": sum(float(e["response_time"]) for e in recent) / len(recent),
            "attempts_on_concept": len(concept_events), "learning_trend": trend, "learning_trend_delta": delta,
            "recent_interactions": [{"problem_id": e["problem_id"], "concept_id": e["concept_id"], "correctness": int(e["correctness"]), "difficulty": e["problem_difficulty"]} for e in recent],
            "local_kg_context": {"prerequisites": prerequisites, "skill_id": current["skill_id"]},
            "current_interaction": {"correctness": int(current["correctness"]), "response_time": float(current["response_time"]), "attempt_number": int(current["attempt_number"])},
            "history_length": len(history)}


def build_states(interactions, recent_window=5, mastery_default=0.0, kg=None):
    states = []
    for learner, events in chronological_groups(interactions).items():
        for i, event in enumerate(events): states.append(state_from_prefix(learner, events[:i + 1], event, recent_window, mastery_default, kg))
    return states


def build_prediction_examples(interactions, splits, recent_window=5, mastery_default=0.0, kg=None):
    """Inputs are prefixes through t; target is correctness at t+1."""
    groups, result = chronological_groups(interactions), {name: [] for name in splits}
    for name, ids in splits.items():
        for learner in sorted(ids):
            events = groups.get(learner, [])
            for i in range(len(events) - 1):
                prefix = events[:i + 1]
                state = state_from_prefix(learner, prefix, events[i], recent_window, mastery_default, kg)
                result[name].append((state, prefix, int(events[i + 1]["correctness"])))
    return result
