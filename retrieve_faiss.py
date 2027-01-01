"""TP8 : retrieval avec FAISS à partir des embeddings sauvegardés."""

import argparse
import time

import faiss
import numpy as np
import torch

from common import load_split, seen_mask

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--k", type=int, default=10)
p.add_argument("--ivf", action="store_true")
p.add_argument("--nlist", type=int, default=64)
args = p.parse_args()

# ---------------------------------------------------------------- Données et embeddings
data = load_split("llo", torch.device("cpu"))
ck = torch.load(args.ckpt, weights_only=True)

user_emb = ck["user_emb"].float().numpy()
item_emb = np.ascontiguousarray(
    ck["item_emb"][1:].float().numpy()
)

users = data["test_u"].numpy()
targets = data["test_i"].numpy()

seen = seen_mask(data, "test")[:, 1:]
seen_np = seen.numpy()

n_seen = seen_np.sum(1)

print(
    f"{len(item_emb)} films, D = {item_emb.shape[1]}, "
    f"{len(users)} requêtes, "
    f"jusqu'à {n_seen.max()} films déjà vus par utilisateur"
)

# ---------------------------------------------------------------- 1. Index exact
index = faiss.IndexFlatIP(item_emb.shape[1])
index.add(item_emb)

k_search = args.k + int(n_seen.max())

q = np.ascontiguousarray(user_emb[users])

t0 = time.perf_counter()
scores, ids = index.search(q, k_search)
t_batch = time.perf_counter() - t0


def filter_seen(ids, users, k):
    """Retire les films déjà vus et garde les k premiers."""
    out = np.empty((len(users), k), dtype=np.int64)

    for r, u in enumerate(users):
        row = ids[r][ids[r] >= 0]
        row = row[~seen_np[u, row]]
        out[r] = row[:k]

    return out


top = filter_seen(ids, users, args.k)

recall_faiss = np.mean([
    (targets[r] - 1) in top[r]
    for r in range(len(users))
])

# ---------------------------------------------------------------- 2. Vérification contre PyTorch
s_torch = torch.from_numpy(q) @ torch.from_numpy(item_emb).T

s_torch = s_torch.masked_fill(
    seen[torch.from_numpy(users)],
    float("-inf")
)

top_torch = s_torch.topk(args.k, dim=1).indices.numpy()

same = np.mean((top == top_torch).all(axis=1))

print(
    f"listes identiques à torch.topk : {same:.4f} des utilisateurs ; "
    f"Recall@{args.k} FAISS {recall_faiss:.4f}"
)

# ---------------------------------------------------------------- 3. Latence
t0 = time.perf_counter()

for r in range(200):
    index.search(q[r:r + 1], k_search)

t_single = (time.perf_counter() - t0) / 200

print(
    f"latence : {1000 * t_batch:.1f} ms pour {len(users)} requêtes "
    f"en un lot ({1e6 * t_batch / len(users):.1f} µs par requête) ; "
    f"{1000 * t_single:.3f} ms pour une requête seule "
    f"(k = {k_search}, {faiss.omp_get_max_threads()} fils)"
)

# ---------------------------------------------------------------- Bonus : index approximatif IVF
if args.ivf:
    quantizer = faiss.IndexFlatIP(item_emb.shape[1])

    ivf = faiss.IndexIVFFlat(
        quantizer,
        item_emb.shape[1],
        args.nlist,
        faiss.METRIC_INNER_PRODUCT
    )

    ivf.train(item_emb)
    ivf.add(item_emb)

    _, exact = index.search(q, args.k)

    for nprobe in (1, 2, 4, 8, 16, args.nlist):
        ivf.nprobe = nprobe

        t0 = time.perf_counter()
        _, approx = ivf.search(q, args.k)
        dt = time.perf_counter() - t0

        rec = np.mean([
            len(set(a) & set(e)) / args.k
            for a, e in zip(approx, exact)
        ])

        print(
            f"IVF nlist={args.nlist} nprobe={nprobe:3d} : "
            f"rappel de l'index {rec:.4f}, "
            f"{1e6 * dt / len(users):.1f} µs par requête"
        )
