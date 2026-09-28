from collections import defaultdict


def chronological_groups(interactions):
    grouped = defaultdict(list)
    for e in interactions: grouped[e["learner_id"]].append(e)
    for learner, events in grouped.items():
        events.sort(key=lambda x: x["interaction_order"])
        orders = [x["interaction_order"] for x in events]
        if orders != list(range(1, len(events) + 1)):
            raise ValueError(f"Invalid/non-contiguous interaction_order for {learner}")
    return dict(grouped)
