import torch
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.graph.node_features import build_node_features
from adaptive_tutor.graph.pyg_data import make_graph_data
from adaptive_tutor.models.pooling import StatePool


def evaluate(encoder, predictor, pool, examples, kg, hops, device):
    encoder.eval(); predictor.eval(); pool.eval()
    labels, probs, losses = [], [], []
    with torch.no_grad():
        for state, history, label in examples:
            local = local_subgraph(kg, state["current_concept_id"], hops)
            feat = build_node_features(local, kg, state, history)
            graph = make_graph_data(local, feat)
            x, edge = graph.x.to(device), graph.edge_index.to(device)
            emb = pool(encoder(x, edge), graph.current_index)
            logit = predictor(emb).reshape(())
            losses.append(torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(float(label), device=device)).item())
            labels.append(label); probs.append(torch.sigmoid(logit).item())
    pred = [int(p >= .5) for p in probs]
    positives = [p for p, y in zip(probs, labels) if y == 1]
    negatives = [p for p, y in zip(probs, labels) if y == 0]
    auc = (sum(1 if p > n else .5 if p == n else 0 for p in positives for n in negatives) / (len(positives)*len(negatives))) if positives and negatives else None
    accuracy = sum(int(p == y) for p, y in zip(pred, labels))/len(labels) if labels else 0.0
    return {"loss": sum(losses)/max(1, len(losses)), "accuracy": accuracy, "auc": auc, "examples": len(labels)}
