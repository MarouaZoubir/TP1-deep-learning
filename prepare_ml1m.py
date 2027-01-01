"""TP8 : MovieLens-1M en retours implicites, découpage temporel et features.

--split llo    : leave-last-out ; dernier film de chaque utilisateur en test,
                 avant-dernier en validation.
--split global : coupure temporelle globale ; la cible de validation
                 (resp. de test) est le premier film vu après T_val
                 (resp. T_test) par un utilisateur qui a un historique
                 avant cette date.
Écrit data/ml1m_<split>.pt et affiche les statistiques demandées au rapport.
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]

AGES = [1, 18, 25, 35, 45, 50, 56]  # age categories
N_OCCUPATIONS = 21

p = argparse.ArgumentParser()
p.add_argument("--src", default=os.environ.get("TP8_RAW", "./ml-1m"))
p.add_argument("--out", default=os.environ.get("TP8_DATA", "./data"))
p.add_argument("--split", choices=["llo", "global"], default="llo")
p.add_argument(
    "--min-rating",
    type=int,
    default=1,
    help="note minimale pour compter une interaction"
)
p.add_argument(
    "--q-val",
    type=float,
    default=0.8,
    help="global : quantile des dates pour T_val"
)
p.add_argument(
    "--q-test",
    type=float,
    default=0.9,
    help="global : quantile des dates pour T_test"
)

args = p.parse_args()


def read_dat(name, encoding="utf-8"):
    """Les fichiers de MovieLens-1M séparent les champs par « :: »."""
    with open(os.path.join(args.src, name), encoding=encoding) as fh:
        return [
            line.rstrip("\n").split("::")
            for line in fh
            if line.strip()
        ]


# ---------------------------------------------------------------- Lecture

ratings = np.array(
    [[int(x) for x in r] for r in read_dat("ratings.dat")],
    dtype=np.int64
)

movies = read_dat("movies.dat", encoding="latin-1")
users = read_dat("users.dat")

print(
    f"notes lues : {len(ratings)}, "
    f"films décrits : {len(movies)}, "
    f"utilisateurs décrits : {len(users)}"
)


# ---------------------------------------------------------------- Retours implicites

ratings = ratings[ratings[:, 2] >= args.min_rating]

uid, mid, ts = ratings[:, 0], ratings[:, 1], ratings[:, 3]


# ---------------------------------------------------------------- Tri déterministe

order = np.lexsort((mid, ts, uid))

uid, mid, ts = uid[order], mid[order], ts[order]


# ---------------------------------------------------------------- Remapping des identifiants

user_ids = np.unique(uid)
item_ids = np.unique(mid)

u = np.searchsorted(user_ids, uid)
i = np.searchsorted(item_ids, mid) + 1

n_users, n_items = len(user_ids), len(item_ids)


# ---------------------------------------------------------------- Leave-last-out

starts = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
ends = np.r_[starts[1:], len(u)]

role = np.zeros(len(u), dtype=np.int64)

if args.split == "llo":

    ok = (ends - starts) >= 3

    role[ends[ok] - 1] = 2  # last: test
    role[ends[ok] - 2] = 1  # penultimate: validation

    t_val = t_test = None

else:

    t_val, t_test = np.quantile(
        ts, [args.q_val, args.q_test]
    ).astype(np.int64)

    role[:] = 3
    role[ts < t_val] = 0
    role[(ts >= t_val) & (ts < t_test)] = 4

    for s, e in zip(starts, ends):

        blk = np.arange(s, e)

        v = blk[
            (ts[blk] >= t_val) & (ts[blk] < t_test)
        ]

        t = blk[ts[blk] >= t_test]

        if len(v) and (ts[blk] < t_val).any():
            role[v[0]] = 1

        if len(t) and (ts[blk] < t_test).any():
            role[t[0]] = 2


# ---------------------------------------------------------------- Extraction des ensembles

def pick(r):
    m = role == r

    return (
        torch.from_numpy(u[m]),
        torch.from_numpy(i[m]),
        torch.from_numpy(ts[m])
    )


train_u, train_i, train_t = pick(0)
val_u, val_i, _ = pick(1)
test_u, test_i, _ = pick(2)
gap_u, gap_i, _ = pick(4)


# ---------------------------------------------------------------- Features des films

item_feats = torch.zeros(n_items + 1, len(GENRES) + 1)

for mov_id, title, genres in movies:

    j = np.searchsorted(item_ids, int(mov_id))

    if j >= n_items or item_ids[j] != int(mov_id):
        continue

    for g in genres.split("|"):
        item_feats[j + 1, GENRES.index(g)] = 1.0

    year = int(title.strip()[-5:-1])

    item_feats[j + 1, -1] = (year - 1990) / 10


# ---------------------------------------------------------------- Features des utilisateurs

user_feats = torch.zeros(
    n_users,
    2 + len(AGES) + N_OCCUPATIONS
)

for us_id, gender, age, occ, _zip in users:

    k = np.searchsorted(user_ids, int(us_id))

    if k >= n_users or user_ids[k] != int(us_id):
        continue

    user_feats[k, 0 if gender == "F" else 1] = 1.0

    user_feats[k, 2 + AGES.index(int(age))] = 1.0

    user_feats[
        k, 2 + len(AGES) + int(occ)
    ] = 1.0


# ---------------------------------------------------------------- Statistiques

n = len(u)

per_user = np.diff(np.r_[starts, n])

counts = np.bincount(i, minlength=n_items + 1)[1:]

top20 = (
    np.sort(counts)[::-1][:int(np.ceil(0.2 * n_items))].sum()
    / n
)

same_ts = (np.diff(ts) == 0) & (np.diff(u) == 0)

print(
    f"utilisateurs {n_users}, films {n_items}, "
    f"interactions {n}, densité {n / (n_users * n_items):.4f}"
)

print(
    f"interactions par utilisateur : min {per_user.min()}, "
    f"médiane {int(np.median(per_user))}, max {per_user.max()}"
)

print(
    f"part des interactions captée par les 20 % de films les plus vus : "
    f"{top20:.3f}"
)

print(
    f"interactions consécutives d'un même utilisateur à la même seconde : "
    f"{same_ts.sum() / (n - n_users):.3f}"
)

last_tied = sum(
    1
    for s, e in zip(starts, ends)
    if e - s >= 2 and ts[e - 1] == ts[e - 2]
)

print(
    f"utilisateurs dont les deux derniers films ont la même date : "
    f"{last_tied / n_users:.3f}"
)

if args.split == "global":

    print(
        f"T_val = {t_val}, T_test = {t_test} "
        f"(quantiles {args.q_val} et {args.q_test})"
    )

print(
    f"entraînement {len(train_u)}, "
    f"validation {len(val_u)} utilisateurs, "
    f"test {len(test_u)} utilisateurs"
)

cold = (~torch.isin(test_u, train_u)).sum().item()

print(
    f"utilisateurs de test sans aucune interaction d'entraînement "
    f"(cold-start) : {cold}"
)


# ---------------------------------------------------------------- Sauvegarde

os.makedirs(args.out, exist_ok=True)

path = os.path.join(
    args.out,
    f"ml1m_{args.split}.pt"
)

torch.save(
    dict(
        n_users=n_users,
        n_items=n_items,
        split=args.split,

        train_u=train_u,
        train_i=train_i,
        train_t=train_t,

        val_u=val_u,
        val_i=val_i,

        test_u=test_u,
        test_i=test_i,

        gap_u=gap_u,
        gap_i=gap_i,

        item_feats=item_feats,
        user_feats=user_feats,

        item_ids=torch.from_numpy(item_ids),
        user_ids=torch.from_numpy(user_ids)
    ),
    path
)

print(
    "écrit :", path,
    "| genres les plus fréquents :",
    Counter(
        g
        for _, _, gs in movies
        for g in gs.split("|")
    ).most_common(3)
)
