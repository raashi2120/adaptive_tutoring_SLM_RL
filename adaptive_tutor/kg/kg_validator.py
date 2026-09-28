from collections import defaultdict


def validate(kg, interactions, splits):
    report = {"kg_entities": {"concepts": len(kg.concepts), "skills": len(kg.skills),
                              "problems": len(kg.problems), "domains": len(kg.ids("Domain"))},
              "learners": {k: len(v) for k, v in splits.items()},
              "invalid_problem_ids": [], "invalid_concept_ids": [], "invalid_skill_ids": [],
              "invalid_problem_concept_links": [], "invalid_concept_skill_links": [],
              "invalid_prerequisite_references": [], "invalid_interaction_orders": [], "learner_overlap": 0}
    grouped = defaultdict(list)
    for e in interactions:
        if e["problem_id"] not in kg.problems: report["invalid_problem_ids"].append(e["problem_id"])
        if e["concept_id"] not in kg.concepts: report["invalid_concept_ids"].append(e["concept_id"])
        if e["skill_id"] not in kg.skills: report["invalid_skill_ids"].append(e["skill_id"])
        if kg.problem_concept.get(e["problem_id"]) != e["concept_id"]: report["invalid_problem_concept_links"].append(e["interaction_id"])
        if kg.concept_skill.get(e["concept_id"]) != e["skill_id"]: report["invalid_concept_skill_links"].append(e["interaction_id"])
        grouped[e["learner_id"]].append(e)
    for learner, events in grouped.items():
        orders = [e["interaction_order"] for e in events]
        if sorted(orders) != list(range(1, len(events) + 1)): report["invalid_interaction_orders"].append(learner)
    for a, rel, b in kg.edges:
        if rel == "PREREQUISITE_OF" and (a not in kg.concepts or b not in kg.concepts): report["invalid_prerequisite_references"].append((a, b))
    names = list(splits)
    for i, name in enumerate(names):
        for other in names[i + 1:]: report["learner_overlap"] += len(splits[name] & splits[other])
    assigned = set().union(*splits.values()) if splits else set()
    report["unassigned_interaction_learners"] = sorted(set(grouped) - assigned)
    report["split_learners_without_interactions"] = sorted(assigned - set(grouped))
    report["counts"] = {k: len(v) if isinstance(v, list) else v for k, v in report.items() if k.startswith(("invalid_", "unassigned_", "split_learners_")) or k == "learner_overlap"}
    return report
