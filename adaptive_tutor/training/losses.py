import torch.nn.functional as F


def next_correctness_loss(logits, labels):
    return F.binary_cross_entropy_with_logits(logits.reshape(-1), labels.float().reshape(-1))
