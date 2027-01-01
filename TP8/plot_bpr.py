import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

runs = {
    "Seed 0": "runs/tt_bpr",
    "Seed 1": "runs/tt_bpr-s1",
    "Seed 2": "runs/tt_bpr-s2",
}

plt.figure(figsize=(9, 5))

for label, path in runs.items():
    files = glob.glob(os.path.join(path, "events.out.tfevents*"))

    if not files:
        print(f"Aucun fichier TensorBoard pour {label}")
        continue

    ea = EventAccumulator(files[0])
    ea.Reload()

    events = ea.Scalars("train/easy_frac")

    steps = [event.step for event in events]
    values = [event.value for event in events]

    plt.plot(steps, values, marker="o", markersize=3, label=label)

    print(
        f"{label}: {len(values)} points | "
        f"première valeur={values[0]:.4f} | "
        f"dernière valeur={values[-1]:.4f}"
    )

plt.xlabel("Époque")
plt.ylabel("Proportion de paires faciles")
plt.title("BPR — Évolution de train/easy_frac")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("bpr_easy_frac.png", dpi=200)
print("\nFigure sauvegardée : bpr_easy_frac.png")
