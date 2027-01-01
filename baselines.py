
"""TP8 : baselines sans réseau de neurones.
Popularité et modèle constant (exercice 2), EASE (bonus).
"""

import argparse
import time
import torch

from common import (
    evaluate,
    full_report,
    get_device,
    item_counts,
    load_split,
    seen_mask,
)

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["pop", "const", "ease"], default="pop")
p.add_argument("--split", default="llo")
p.add_argument("--tag", default=None)
p.add_argument(
    "--no-filter",
    action="store_true",
    help="question 2.3 : ne pas retirer les films déjà vus",
)
p.add_argument(
    "--ties",
    choices=["pessimistic", "optimistic"],
    default="pessimistic",
    help="question 2.4",
)
p.add_argument(
    "--lambdas",
    type=float,
    nargs="+",
    default=[100, 300, 1000, 3000],
    help="EASE : lambdas testés",
)
args = p.parse_args()

device = get_device()
data = load_split(args.split, device)
U, I = data["n_users"], data["n_items"]
t0 = time.time()

if args.model == "pop":
    # Popularité : nombre d'interactions d'entraînement par film.
    pop = item_counts(data).float()
    pop[0] = 0.0  # Le padding ne doit jamais être recommandé.

    def score_fn(u):
        return pop.expand(len(u), -1)

    extra = {}

elif args.model == "const":
    # Modèle constant : tous les films ont exactement le même score.
    def score_fn(u):
        return torch.zeros(len(u), I + 1, device=device)

    extra = {}

else:
    # EASE (bonus).
    X = torch.zeros(U, I + 1, device=device)
    X[data["train_u"], data["train_i"]] = 1.0

    G = X.T @ X
    seen_val = seen_mask(data, "val")
    best = None

    for lam in args.lambdas:
        P = torch.linalg.inv(
            G + lam * torch.eye(I + 1, device=device)
        )
        B = -P / torch.diag(P)[None, :]
        B.fill_diagonal_(0.0)

        ev = evaluate(
            lambda u: X[u] @ B,
            seen_val,
            data["val_u"],
            data["val_i"],
            topk_lists=0,
        )

        print(
            f"EASE lambda = {lam:g} : "
            f"NDCG@10 val {ev['NDCG@10']:.4f}"
        )

        if best is None or ev["NDCG@10"] > best[0]:
            best = (ev["NDCG@10"], lam, B)

    _, lam, B = best

    X_test = X.clone()
    X_test[data["val_u"], data["val_i"]] = 1.0
    X_test[data["gap_u"], data["gap_i"]] = 1.0

    def score_fn(u):
        return X_test[u] @ B

    extra = {"lambda": lam}


tag = args.tag or (
    args.model
    + ("-nofilter" if args.no_filter else "")
    + ("-optimistic" if args.ties == "optimistic" else "")
)

if args.no_filter or args.ties != "pessimistic" or args.model == "const":
    ev = evaluate(
        score_fn,
        seen_mask(data, "test"),
        data["test_u"],
        data["test_i"],
        ties=args.ties,
        filter_seen=not args.no_filter,
        topk_lists=0,
    )

    print(
        tag,
        {
            k: round(v, 4)
            for k, v in ev.items()
            if k.startswith(("R@", "NDCG"))
        },
    )

else:
    row, _ = full_report(
        tag,
        args.model,
        data,
        score_fn,
        extra=extra,
        csv_path="results_baselines.csv",
    )
    print(row)

print(f"{time.time() - t0:.1f} s")

