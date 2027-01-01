
"""TP8 : fonctions de coût pour la recommandation
(pointwise, pairwise, listwise).
"""

import torch
import torch.nn.functional as F


def softmax_in_batch(u, v, item_ids, tau=0.1, log_q=None):
    """Softmax échantillonnée avec négatifs in-batch."""

    logits = (u @ v.T) / tau

    if log_q is not None:
        logits = logits - log_q[item_ids][None, :]

    same = item_ids[:, None] == item_ids[None, :]
    eye = torch.eye(len(u), dtype=torch.bool, device=u.device)

    logits = logits.masked_fill(same & ~eye, float("-inf"))

    target = torch.arange(len(u), device=u.device)

    return F.cross_entropy(logits, target)


def bce(s_pos, s_neg):
    """Perte pointwise."""
    logits = torch.cat([s_pos, s_neg])
    labels = torch.cat([
        torch.ones_like(s_pos),
        torch.zeros_like(s_neg)
    ])

    return F.binary_cross_entropy_with_logits(logits, labels)


def bpr(s_pos, s_neg):
    """Perte pairwise."""
    return -F.logsigmoid(s_pos - s_neg).mean()

