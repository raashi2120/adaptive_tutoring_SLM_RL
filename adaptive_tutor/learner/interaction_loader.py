from adaptive_tutor.io import read_jsonl

REQUIRED = {"learner_id", "interaction_id", "problem_id", "concept_id", "skill_id", "problem_difficulty", "question_type", "correctness", "response_time", "attempt_number", "interaction_order", "previous_concept_mastery", "updated_concept_mastery"}


def load_interactions(path):
    result = list(read_jsonl(path))
    for i, e in enumerate(result, 1):
        missing = REQUIRED - e.keys()
        if missing: raise ValueError(f"Interaction row {i} missing {sorted(missing)}")
        if e["correctness"] not in (0, 1): raise ValueError(f"Non-binary correctness at row {i}")
    return result
