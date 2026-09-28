import json
import random
from pathlib import Path
import torch
from torch import nn
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.graph.node_features import build_node_features
from adaptive_tutor.graph.pyg_data import make_graph_data
from adaptive_tutor.models.gat import GATEncoder
from adaptive_tutor.models.pooling import StatePool
from adaptive_tutor.training.losses import next_correctness_loss
from adaptive_tutor.training.evaluate_gat import evaluate


def seed_all(seed):
    random.seed(seed); torch.manual_seed(seed)


def make_model(config, device):
    g = config["gat"]
    encoder = GATEncoder(g["input_dim"], g["hidden_dim"], g["output_dim"], g["num_layers"], g["num_heads"], g["dropout"]).to(device)
    predictor = nn.Linear(g["output_dim"], 1).to(device)
    pool = StatePool(g["output_dim"], g.get("aggregation", "current")).to(device)
    return encoder, predictor, pool


def fit(config, kg, examples, output_dir):
    t = config["training"]
    seed_all(t["seed"])
    random.Random(t["seed"]).shuffle(examples["train"])
    train = examples["train"][:t["max_train_examples"]]
    val = examples["val"][:t["max_eval_examples"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, predictor, pool = make_model(config, device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()) + list(pool.parameters()), lr=t["learning_rate"])
    metrics = {"train_examples": len(train), "validation_examples": len(val), "epochs": []}
    for epoch in range(t["epochs"]):
        encoder.train(); predictor.train(); pool.train()
        random.shuffle(train)
        losses = []
        batch_size = max(1, int(t["batch_size"]))
        for start in range(0, len(train), batch_size):
            batch = train[start:start + batch_size]
            optimizer.zero_grad()
            for state, history, target in batch:
                local = local_subgraph(kg, state["current_concept_id"], config["kg"]["local_hops"])
                graph = make_graph_data(local, build_node_features(local, kg, state, history, config["features"]["response_time_scale_seconds"]))
                x, edges = graph.x.to(device), graph.edge_index.to(device)
                emb = pool(encoder(x, edges), graph.current_index)
                logits = predictor(emb)
                loss = next_correctness_loss(logits, torch.tensor([float(target)], device=device))
                (loss / len(batch)).backward()
                losses.append(loss.item())
            optimizer.step()
        val_metrics = evaluate(encoder, predictor, pool, val, kg, config["kg"]["local_hops"], device)
        metrics["epochs"].append({"epoch": epoch + 1, "train_loss": sum(losses)/max(1, len(losses)), "validation": val_metrics})
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "pool": pool.state_dict(),
                "config": config}, output_dir / "gat_checkpoint.pt")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return metrics, (encoder, predictor, pool, device)
