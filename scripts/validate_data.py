import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import yaml
from adaptive_tutor.io import read_jsonl
from adaptive_tutor.kg.neo4j_loader import load_kg
from adaptive_tutor.kg.kg_validator import validate
from adaptive_tutor.learner.interaction_loader import load_interactions

cfg = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
raw = root / cfg["data"]["raw_dir"]
states = {name: list(read_jsonl(raw / cfg["data"][key])) for name, key in
          (("train", "train_states_file"), ("val", "validation_states_file"), ("test", "test_states_file"))}
splits = {name: {r["learner_id"] for r in rows} for name, rows in states.items()}
kg = load_kg()
interactions = load_interactions(raw / cfg["data"]["interactions_file"])
report = validate(kg, interactions, splits)
report["interaction_records"] = len(interactions)
report["kg_relationships"] = {rel: sum(1 for _, r, _ in kg.edges if r == rel) for rel in sorted({r for _, r, _ in kg.edges})}
# Verify all reference-state entities and explicit prerequisite references against Neo4j.
reference_issues = []
for split, rows in states.items():
    for row in rows:
        concept, skill, problem = row["current_concept_id"], row["current_skill_id"], row["current_problem_id"]
        if concept not in kg.concepts or kg.concept_skill.get(concept) != skill or kg.problem_concept.get(problem) != concept:
            reference_issues.append((split, row["state_id"]))
        for prereq in (row.get("kg_context") or {}).get("prerequisites", []):
            if prereq not in kg.concepts or (prereq, "PREREQUISITE_OF", concept) not in kg.edges:
                reference_issues.append((split, row["state_id"], "prerequisite", prereq))
report["invalid_reference_states"] = len(reference_issues)
report["counts"]["invalid_reference_states"] = len(reference_issues)
report["reference_state_rows"] = {k: len(v) for k, v in states.items()}
out = root / cfg["data"]["processed_dir"] / "validation_report.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
if any(report["counts"].get(k, 0) for k in report["counts"] if k != "learner_overlap"):
    raise SystemExit("Validation failed; see report above")
