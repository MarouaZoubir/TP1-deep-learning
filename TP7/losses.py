import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent(z1, z2, tau=0.2):
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    logits = z @ z.T / tau

    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))

    targets = torch.cat([
        torch.arange(n, 2 * n),
        torch.arange(0, n)
    ]).to(z.device)

    return F.cross_entropy(logits, targets)


def batch_hard_triplet(emb, labels, margin=0.2):
    """
    Batch-hard triplet loss.
    Pour chaque ancre :
    - positif : exemple de même classe le plus éloigné
    - négatif : exemple d'une autre classe le plus proche
    """
    z = F.normalize(emb, dim=1)

    # Distances euclidiennes entre tous les embeddings normalisés
    d = (2 - 2 * z @ z.T).clamp_min(1e-12).sqrt()

    same = labels[:, None].eq(labels[None, :])
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)

    # On exclut l'ancre elle-même des positifs
    d_ap = d.masked_fill(~(same & ~eye), float("-inf")).amax(dim=1)

    # On exclut tous les exemples de la même classe des négatifs
    d_an = d.masked_fill(same, float("inf")).amin(dim=1)

    losses = F.relu(d_ap - d_an + margin)

    return losses.mean(), (losses > 0).float().mean()



class ArcFaceHead(nn.Module):
    """ArcFace : un prototype par classe, marge additive sur l'angle."""

    def __init__(self, dim, n_classes, s=30.0, m=0.3):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.W)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(
            F.normalize(emb, dim=1),
            F.normalize(self.W, dim=1)
        )
        theta = torch.acos(cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        target = F.one_hot(labels.long(), cos.size(1)).bool()
        logits = torch.where(target, torch.cos(theta + self.m), cos)
        return F.cross_entropy(logits * self.s, labels.long())
