import math
from adaptive_tutor.learner.feature_builder import summarize_concepts

TYPE_ORDER = ("Concept", "Skill", "Problem", "Domain")
FEATURE_DIM = 16


def static_kg_features(local):
    nodes = local["nodes"]
    degrees = {n["id"]: 0 for n in nodes}
    for a, _, b in local["edges"]:
        degrees[a] += 1; degrees[b] += 1
    return {n["id"]: [float(n["type"] == x) for x in TYPE_ORDER] + [math.log1p(degrees[n["id"]])]
            for n in nodes}


def learner_specific_features(local, state, history, response_time_scale=120.0):
    nodes = local["nodes"]
    stats = summarize_concepts(history, state["interaction_order"])
    result = {}
    for node in nodes:
        entity = node["id"]
        s = stats.get(entity, {})
        is_current_problem = float(entity == state["current_problem_id"])
        result[entity] = [float(entity == state["current_concept_id"]), float(s.get("mastery", 0.0)),
                          float(s.get("interacted", 0.0)), float(s.get("accuracy", 0.0)),
                          min(float(s.get("attempts", 0))/20, 1.0), min(float(s.get("response_time", 0))/response_time_scale, 1.0),
                          max(-1.0, min(1.0, float(s.get("trend", 0.0)))),
                          (1.0/(1.0+float(s.get("recency", 0.0)))) if s.get("interacted", 0.0) else 0.0,
                          float(state["problem_difficulty"])/5.0 * is_current_problem, is_current_problem,
                          min(float(state["current_interaction"]["attempt_number"])/10, 1.0) * is_current_problem]
    return result


def build_node_features(local, kg, state, history, response_time_scale=120.0):
    nodes = local["nodes"]
    static = static_kg_features(local)
    dynamic = learner_specific_features(local, state, history, response_time_scale)
    out = []
    for node in nodes:
        entity = node["id"]
        row = static[entity] + dynamic[entity]
        if len(row) != FEATURE_DIM: raise AssertionError(f"Expected {FEATURE_DIM}, got {len(row)}")
        out.append(row)
    return out
