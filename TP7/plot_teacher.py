
import pandas as pd
import matplotlib.pyplot as plt

# 1. Charger les résultats
df = pd.read_csv("results_eval.csv")

# 2. Garder uniquement les résultats avec 100 % des labels
#    et la représentation h
data = df[
    (df["label_frac"] == 1.0) &
    (df["space"] == "h")
].copy()

# 3. Séparer les checkpoints du teacher
teacher = data[
    data["tag"].str.startswith("teacher-")
].copy()

teacher["epochs"] = teacher["ckpt_epoch"].astype(int)
teacher = teacher.sort_values("epochs")

# 4. Récupérer notre propre modèle SimCLR (30 epochs)
own = data[data["tag"] == "e30"].copy()

# Vérifier que les données sont bien présentes
print("Checkpoints du teacher :")
print(teacher[["epochs", "knn", "probe"]])

print("\nNotre modèle SimCLR :")
print(own[["ckpt_epoch", "knn", "probe"]])

if own.empty:
    raise ValueError("Résultats de notre modèle e30 introuvables.")

# 5. Créer le graphique
plt.figure(figsize=(10, 7))

# Courbe k-NN du teacher
plt.plot(
    teacher["epochs"],
    teacher["knn"],
    marker="o",
    linewidth=2,
    markersize=7,
    label="Teacher - k-NN"
)

# Courbe Linear Probe du teacher
plt.plot(
    teacher["epochs"],
    teacher["probe"],
    marker="s",
    linewidth=2,
    markersize=7,
    label="Teacher - Linear probe"
)

# 6. Ajouter notre modèle à 30 epochs
own_epochs = own["ckpt_epoch"].astype(int)

# Notre k-NN
plt.scatter(
    own_epochs,
    own["knn"],
    marker="*",
    s=300,
    color="red",
    edgecolors="black",
    linewidths=0.8,
    zorder=10,
    label="Our SimCLR - k-NN"
)

# Notre Linear Probe
plt.scatter(
    own_epochs,
    own["probe"],
    marker="*",
    s=300,
    color="green",
    edgecolors="black",
    linewidths=0.8,
    zorder=10,
    label="Our SimCLR - Linear probe"
)

# 7. Configurer les axes
plt.xscale("log")
plt.xlabel("Number of epochs (log scale)", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)

plt.title(
    "SimCLR accuracy vs training epochs",
    fontsize=15
)

plt.grid(
    True,
    which="both",
    linestyle="--",
    alpha=0.5
)

plt.legend(fontsize=11)
plt.tight_layout()

# 8. Sauvegarder le graphique
plt.savefig(
    "teacher_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nGraphique sauvegardé : teacher_accuracy.png")

