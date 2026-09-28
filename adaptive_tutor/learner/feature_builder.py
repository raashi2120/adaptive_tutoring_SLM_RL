def summarize_concepts(history, current_order, default_mastery=0.0, window=5):
    """All metrics use only events whose order is <= current_order."""
    by_concept = {}
    for e in history:
        if e["interaction_order"] <= current_order:
            by_concept.setdefault(e["concept_id"], []).append(e)
    result = {}
    for concept, events in by_concept.items():
        recent = events[-window:]
        values = [int(e["correctness"]) for e in events]
        if len(values) >= 4:
            recent_avg = sum(values[-3:]) / 3
            previous = values[:-3][-3:]
            trend = recent_avg - sum(previous) / len(previous)
        else: trend = 0.0
        result[concept] = {"mastery": float(events[-1]["updated_concept_mastery"]), "interacted": 1.0,
                           "accuracy": sum(int(e["correctness"]) for e in recent) / len(recent), "attempts": len(events),
                           "response_time": sum(float(e["response_time"]) for e in recent) / len(recent),
                           "trend": trend, "recency": current_order - events[-1]["interaction_order"]}
    return result
