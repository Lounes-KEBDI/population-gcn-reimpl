import numpy as np
import pandas as pd
import time
from sklearn.model_selection import StratifiedKFold
from src.datasets.abide import load_abide
from src.features import compute_features, select_features
from src.graph import build_graph, chebyshev_polynomials, random_graph
from src.baselines import ridge_baseline, ridge_tuned
from src.train import train_gcn


# Une fonction par expérience : elle reçoit un fold et une graine, et renvoie (acc, auc).
# `fold` est un dictionnaire qui contient tout ce qui est calculé une seule fois par fold.

def e1_gcn_population(fold, seed):
    return train_gcn(fold["X_sel"], fold["T"], fold["y"], fold["train"], fold["test"], seed)


def e2_gcn_random(fold, seed):
    T_rand = chebyshev_polynomials(random_graph(fold["W"], seed))
    return train_gcn(fold["X_sel"], T_rand, fold["y"], fold["train"], fold["test"], seed)


def e3_ridge(fold, seed):
    return ridge_baseline(fold["X_sel"], fold["y"], fold["train"], fold["test"])

def e4_ridge_tuned(fold, seed) :
    acc, auc, alpha = ridge_tuned(fold["X"], fold["X_sel"], fold["y"], fold["train"], fold["test"])
    print("l'alpha choisi : ", alpha)
    return acc, auc

def e5_gcn_no_graph(fold, seed):
    n = len(fold["y"])
    T_id = np.stack([np.eye(n)]*4)
    return train_gcn(fold["X_sel"], T_id, fold["y"], fold["train"], fold["test"], seed)

def e6_ridge_site_sex(fold, seed):
    site, sex = fold["site"], fold["sex"]
    site_oh = (site[:, np.newaxis] == np.unique(site)[np.newaxis, :]).astype(float)
    sex01 = (sex == 2).astype(float)[:, np.newaxis]

    def augment(M):
        return np.hstack([M, site_oh, sex01])

    acc, auc, alpha = ridge_tuned(fold["X"], fold["X_sel"], fold["y"], fold["train"], fold["test"],augment=augment)

    print("l'alpha choisi : ", alpha)
    return acc, auc

def e7_ridge_site_mean(fold, seed):
    site = fold["site"]

    def augment(M):
        # Moyenne de M sur les sujets de chaque site (test compris, sans les labels)
        moyennes = np.zeros_like(M)                      # 871 × 2000
        for s in np.unique(site):
            lignes = site == s                           # (871,) booléens
            moyennes[lignes] = M[lignes].mean(axis=0)    # (2000,) recopié sur les lignes du site
        return np.hstack([M, moyennes])                  # 871 × 4000

    acc, auc, alpha = ridge_tuned(fold["X"], fold["X_sel"], fold["y"], fold["train"], fold["test"], augment=augment)

    print("l'alpha choisi : ", alpha)
    return acc, auc

# Nom de l'expérience → (fonction, nombre de graines)
METHODS = {
    "E1_gcn_population": (e1_gcn_population, 10),
    "E2_gcn_random": (e2_gcn_random, 10),
    "E3_ridge": (e3_ridge, 1),
    "E4_ridge_tuned": (e4_ridge_tuned, 1),
    "E5_gcn_no_graph": (e5_gcn_no_graph, 10),
    "E6_ridge_site_sex": (e6_ridge_site_sex, 1),
    "E7_ridge_site_mean": (e7_ridge_site_mean, 1),
}


if __name__ == "__main__":

    abide = load_abide('data')
    X = compute_features(abide.rois_ho)
    y = abide.phenotypic['DX_GROUP'].to_numpy()
    sex = abide.phenotypic['SEX'].to_numpy()
    site = abide.phenotypic['SITE_ID'].to_numpy()

    rows = []
    t0 = time.time()

    for k, (train_idx, test_idx) in enumerate(StratifiedKFold(n_splits=10).split(X, y)):
        X_sel = select_features(X, y, train_idx)
        W = build_graph(X_sel, sex, site)
        fold = {"X": X, "X_sel": X_sel, "W": W, "T": chebyshev_polynomials(W), "y": y,
                "sex": sex, "site": site, "train": train_idx, "test": test_idx}

        for nom, (fonction, n_seeds) in METHODS.items():
            accs, aucs = [], []
            for s in range(n_seeds):
                acc, auc = fonction(fold, s)
                accs.append(acc)
                aucs.append(auc)
                rows.append({"experiment": nom, "fold": k + 1, "seed": s,
                             "n_test": len(test_idx), "acc": acc, "auc": auc})
            print(f"fold {k + 1} | {nom:18s} | acc moy {np.mean(accs):.3f} | auc moy {np.mean(aucs):.3f} | {time.time() - t0:.0f}s")

        # Réécrit à chaque fold : rien n'est perdu si le script s'arrête en route
        pd.DataFrame(rows).to_csv("results/results.csv", index=False)
