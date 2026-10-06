"""Download/load configured Qwen and generate a quick local response."""
import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import torch
import yaml
from adaptive_tutor.models.qwen import load_qwen

parser = argparse.ArgumentParser()
parser.add_argument("prompt", nargs="?", default="Explain fractions to a middle-school learner.")
args = parser.parse_args()

config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
model_name = config["qwen"]["model_name"]
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer, model = load_qwen(model_name, device=device)
inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=160, do_sample=True,
                            temperature=0.7, top_p=0.9)
print(tokenizer.decode(output[0], skip_special_tokens=True))
