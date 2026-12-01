import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})

ENCRE = "#0b0b0b"
ENCRE_2 = "#52514e"
GRILLE = "#d9d8d4"
ROUGE = "#e34948"
COULEURS = {"GCN": "#a8cbf3", "Ridge": "#fbc7ac"}

EXPERIENCES = [
    ("E1_gcn_population", "E1\npop.\ngraph", "GCN"),
    ("E2_gcn_random", "E2\nrandom\ngraph", "GCN"),
    ("E3_ridge", "E3\ndefault\nα", "Ridge"),
    ("E4_ridge_tuned", "E4\ntuned\nα", "Ridge"),
    ("E5_gcn_no_graph", "E5\nno\ngraph", "GCN"),
    ("E6_ridge_site_sex", "E6\n+ site,\nsex", "Ridge"),
    ("E7_ridge_site_mean", "E7\n+ site\nmean", "Ridge"),
]


def par_fold(df, experience, metrique):
    d = df[df["experiment"] == experience]
    return d.groupby("fold")[metrique].mean().sort_index().to_numpy()


def boxplots(ax, valeurs, noms, couleurs, titre, ylabel):
    boites = ax.boxplot(
        valeurs, tick_labels=noms, widths=0.6, patch_artist=True,
        boxprops=dict(edgecolor=ENCRE_2, linewidth=0.8),
        whiskerprops=dict(color=ENCRE_2, linewidth=0.8),
        capprops=dict(color=ENCRE_2, linewidth=0.8),
        medianprops=dict(color=ENCRE, linewidth=1.5),
        flierprops=dict(marker="o", markersize=3.5, markerfacecolor="none", markeredgecolor=ENCRE_2),
    )
    for boite, couleur in zip(boites["boxes"], couleurs):
        boite.set_facecolor(couleur)
    moyennes = [v.mean() for v in valeurs]
    ax.plot(range(1, len(valeurs) + 1), moyennes, "o", color=ROUGE, markersize=5,
            markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    ax.set_title(titre, color=ENCRE, loc="left")
    ax.set_ylabel(ylabel, color=ENCRE_2)
    ax.grid(axis="y", color=GRILLE, linewidth=0.6)
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(ENCRE_2)
    ax.tick_params(colors=ENCRE_2)
    ax.tick_params(axis="x", labelsize=7)


if __name__ == "__main__":
    df = pd.read_csv("results/results.csv")

    noms = [e[1] for e in EXPERIENCES]
    couleurs = [COULEURS[e[2]] for e in EXPERIENCES]
    acc = [par_fold(df, e[0], "acc") for e in EXPERIENCES]
    auc = [par_fold(df, e[0], "auc") for e in EXPERIENCES]

    fig, (ax_acc, ax_auc) = plt.subplots(1, 2, figsize=(7, 3))
    boxplots(ax_acc, acc, noms, couleurs, "(a) ABIDE accuracy", "Accuracy per fold")
    boxplots(ax_auc, auc, noms, couleurs, "(b) ABIDE AUC", "AUC per fold")

    legende = [
        Patch(facecolor=COULEURS["GCN"], edgecolor=ENCRE_2, label="GCN"),
        Patch(facecolor=COULEURS["Ridge"], edgecolor=ENCRE_2, label="Ridge classifier"),
        Line2D([], [], marker="o", linestyle="none", color=ROUGE, markersize=5,
               markeredgecolor="white", label="Mean over the 10 folds"),
    ]
    fig.legend(handles=legende, loc="upper center", ncol=3, frameon=False, labelcolor=ENCRE_2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("results/fig2_abide.pdf", metadata={"CreationDate": None})
    fig.savefig("results/fig2_abide.png", dpi=200)

    for e, a, b in zip(EXPERIENCES, acc, auc):
        print(f"{e[0]:20s} : accuracy moyenne {a.mean():.4f} | AUC moyenne {b.mean():.4f}")
    print("Figure sauvegardée : results/fig2_abide.pdf et results/fig2_abide.png")
