from pathlib import Path
import shutil

SOURCE = Path(r"C:\Users\acer\Downloads")
DEST = Path("data/raw")
FILES = ["interactions.jsonl", "learner_states_train.jsonl", "learner_states_val.jsonl", "learner_states_test.jsonl"]
DEST.mkdir(parents=True, exist_ok=True)
for name in FILES:
    src = SOURCE / name
    if src.exists(): shutil.copy2(src, DEST / name)
    else: raise FileNotFoundError(src)
print("Imported:", ", ".join(FILES))
