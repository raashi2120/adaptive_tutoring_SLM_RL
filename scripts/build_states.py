from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import yaml
from adaptive_tutor.io import read_jsonl, write_jsonl
from adaptive_tutor.kg.neo4j_loader import load_kg
from adaptive_tutor.learner.interaction_loader import load_interactions
from adaptive_tutor.learner.state_builder import build_states

cfg = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
raw = root / cfg["data"]["raw_dir"]
kg = load_kg()
interactions = load_interactions(raw / cfg["data"]["interactions_file"])
states = build_states(interactions, cfg["features"]["recent_window"], cfg["features"]["mastery_default"], kg)
splits = {name: {r["learner_id"] for r in read_jsonl(raw / cfg["data"][key])} for name, key in
          (("train", "train_states_file"), ("val", "validation_states_file"), ("test", "test_states_file"))}
processed = root / cfg["data"]["processed_dir"]
for name, learners in splits.items(): write_jsonl(processed / f"learner_states_{name}.jsonl", (s for s in states if s["learner_id"] in learners))
print(f"Built {len(states)} temporal states from interaction prefixes; action/prompt fields are excluded.")
