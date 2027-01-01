import csv
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

by = defaultdict(list)

with open("results.csv", newline="") as f:
    for row in csv.DictReader(f):
        model = row["model"]
        if "leak" in model or model.endswith("-cpu"):
            continue
        by[model].append(row)

fig, ax = plt.subplots(figsize=(9, 6))

for model, rows in sorted(by.items()):
    crps = mean(float(r["CRPS"]) for r in rows)
    train = sum(float(r["train_s"]) for r in rows)
    infer = mean(float(r["infer_s_per_1k"]) for r in rows)
    cost = train + infer

    family = "Chronos zero-shot" if model.startswith("chronos-2") else "Modèle entraîné"
    marker = "s" if family == "Chronos zero-shot" else "o"

    ax.scatter(crps, cost, marker=marker, s=75, label=model)
    ax.annotate(model, (crps, cost), xytext=(5, 5),
                textcoords="offset points", fontsize=8)

ax.set_xlabel("CRPS moyen (plus faible = meilleur)")
ax.set_ylabel("Coût mesuré (secondes)")
ax.set_title("Compromis précision / coût des modèles")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figs/cout_vs_crps.png", dpi=160)
print("Graphique créé : figs/cout_vs_crps.png")
