import numpy as np
import matplotlib
matplotlib.use("Agg")  # dessine dans un fichier, sans ouvrir de fenêtre
import matplotlib.pyplot as plt

# Couleurs : texte, boîtes, grille, et le point rouge de la moyenne (comme la Fig. 2)
ENCRE = "#0b0b0b"
ENCRE_2 = "#52514e"
BOITE = "#e8e7e3"
GRILLE = "#d9d8d4"
ROUGE = "#e34948"


def boxplots(ax, valeurs, noms, titre, ylabel):
    ax.boxplot(
        valeurs, tick_labels=noms, widths=0.5, patch_artist=True,
        boxprops=dict(facecolor=BOITE, edgecolor=ENCRE_2, linewidth=1),
        whiskerprops=dict(color=ENCRE_2, linewidth=1),
        capprops=dict(color=ENCRE_2, linewidth=1),
        medianprops=dict(color=ENCRE, linewidth=2),
        flierprops=dict(marker="o", markersize=5, markerfacecolor="none", markeredgecolor=ENCRE_2),
    )
    moyennes = [v.mean() for v in valeurs]
    ax.plot(range(1, len(valeurs) + 1), moyennes, "o", color=ROUGE, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label="moyenne des 10 folds", zorder=3)
    ax.set_title(titre, color=ENCRE, loc="left")
    ax.set_ylabel(ylabel, color=ENCRE_2)
    ax.grid(axis="y", color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(ENCRE_2)
    ax.tick_params(colors=ENCRE_2)


if __name__ == "__main__":
    r = np.load("results/abide.npz")

    # Une valeur par fold, forme (10,). Pour les GCN, c'est la moyenne des 10 graines
    # (axis=1). Chaque boîte résume donc 10 valeurs.
    noms = ["GCN\n(graphe de population)", "GCN\n(graphe aléatoire)", "Ridge\n(sans graphe)"]
    acc = [r["acc_gcn"].mean(axis=1), r["acc_rand"].mean(axis=1), r["acc_ridge"]]
    auc = [r["auc_gcn"].mean(axis=1), r["auc_rand"].mean(axis=1), r["auc_ridge"]]

    fig, (ax_acc, ax_auc) = plt.subplots(1, 2, figsize=(11, 5))
    boxplots(ax_acc, acc, noms, "(a) ABIDE : accuracy", "Accuracy par fold")
    boxplots(ax_auc, auc, noms, "(b) ABIDE : AUC", "AUC par fold")
    # Une seule légende pour les deux graphiques, en haut, hors des données
    fig.legend(*ax_acc.get_legend_handles_labels(), loc="upper center", frameon=False,
               labelcolor=ENCRE_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("results/fig2_abide.png", dpi=200)

    for nom, a, b in zip(noms, acc, auc):
        print(f"{nom.replace(chr(10), ' '):28s} : accuracy moyenne {a.mean():.4f} | AUC moyenne {b.mean():.4f}")
    print("Figure sauvegardée : results/fig2_abide.png")
