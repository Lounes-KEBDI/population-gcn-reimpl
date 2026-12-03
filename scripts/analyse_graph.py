import numpy as np
from scipy.sparse.csgraph import shortest_path
from sklearn.model_selection import StratifiedKFold

from src.datasets.abide import load_abide
from src.features import compute_features, select_features
from src.graph import build_graph, phenotypic_graph


def effectifs(y, sex, site):
    print(f"Sujets : {len(y)} | autistes : {np.sum(y == 1)} | contrôles : {np.sum(y == 2)}")
    print(f"Hommes : {np.sum(sex == 1)} | femmes : {np.sum(sex == 2)} | sites : {len(np.unique(site))}")


def durees_enregistrement(timeseries, site):
    durees = np.array([ts.shape[0] for ts in timeseries])
    i_min, i_max = np.argmin(durees), np.argmax(durees)
    print(f"Durée des enregistrements : de {durees[i_min]} ({site[i_min]}) à {durees[i_max]} ({site[i_max]}) instants")


def paires_phenotypiques(sex, site):
    pheno = phenotypic_graph(sex, site)
    i, j = np.triu_indices(len(sex), k=1)
    for c in range(3):
        print(f"Paires avec {c} critère(s) en commun : {np.mean(pheno[i, j] == c):.1%}")


def aretes(W):
    N = W.shape[0]
    n_paires = N * (N - 1) // 2
    n_aretes = np.sum(W > 0) // 2
    voisins = np.sum(W > 0, axis=1)
    print(f"Arêtes : {n_aretes} sur {n_paires} paires possibles (densité {n_aretes / n_paires:.2%})")
    print(f"Voisins par sujet : moyenne {voisins.mean():.1f}, min {voisins.min()}, max {voisins.max()}")


def diametre(W):
    distances = shortest_path(W > 0, unweighted=True)
    print(f"Diamètre : {distances.max():.0f}")


def homophilie(W, y):
    meme_diagnostic = y[:, np.newaxis] == y[np.newaxis, :]
    part_graphe = W[meme_diagnostic].sum() / W.sum()
    N = len(y)
    n1 = np.sum(y == 1)
    n2 = N - n1
    part_hasard = (n1 * (n1 - 1) + n2 * (n2 - 1)) / (N * (N - 1))
    print(f"Part du poids des arêtes entre sujets de même diagnostic : {part_graphe:.2%} (hasard : {part_hasard:.2%})")


def sites_absents(X, y, site):
    total = 0
    for k, (train, test) in enumerate(StratifiedKFold(n_splits=10).split(X, y)):
        absents = ~np.isin(site[test], site[train])
        total += absents.sum()
        print(f"fold {k + 1} : {len(np.unique(site[test]))} site(s) en test, "
              f"{absents.sum()} sujets sur {len(test)} d'un site absent de l'entraînement")
    print(f"Total : {total} sur {len(y)} ({total / len(y):.1%})")


def recouvrement_entrainement(X, y):
    trains = [train for train, _ in StratifiedKFold(n_splits=10).split(X, y)]
    communs = [len(np.intersect1d(trains[a], trains[b])) for a in range(10) for b in range(a + 1, 10)]
    tailles = [len(t) for t in trains]
    print(f"Sujets d'entraînement communs à deux folds : de {min(communs)} à {max(communs)} "
          f"(ensembles d'entraînement de {min(tailles)} à {max(tailles)} sujets)")


if __name__ == "__main__":
    abide = load_abide("data")
    X = compute_features(abide.rois_ho)
    y = abide.phenotypic["DX_GROUP"].to_numpy()
    sex = abide.phenotypic["SEX"].to_numpy()
    site = abide.phenotypic["SITE_ID"].to_numpy()

    print("== Données ==")
    effectifs(y, sex, site)
    durees_enregistrement(abide.rois_ho, site)
    paires_phenotypiques(sex, site)

    print("\n== Graphe du fold 1 ==")
    train, _ = next(StratifiedKFold(n_splits=10).split(X, y))
    W = build_graph(select_features(X, y, train), sex, site)
    aretes(W)
    diametre(W)
    homophilie(W, y)

    print("\n== Folds ==")
    sites_absents(X, y, site)
    recouvrement_entrainement(X, y)
