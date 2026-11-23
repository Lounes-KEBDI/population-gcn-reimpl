import numpy as np
import time
from sklearn.model_selection import StratifiedKFold
from src.datasets.abide import load_abide
from src.features import compute_features, select_features
from src.graph import build_graph, chebyshev_polynomials, random_graph
from src.baselines import ridge_baseline
from src.train import train_gcn

if __name__=="__main__":

    abide = load_abide('data')
    X = compute_features(abide.rois_ho)
    y = abide.phenotypic['DX_GROUP'].to_numpy()
    sex = abide.phenotypic['SEX'].to_numpy()
    site = abide.phenotypic['SITE_ID'].to_numpy()
    n_seeds = 10

    acc_gcn, auc_gcn = np.zeros((10,10)), np.zeros((10,10))
    acc_rand, auc_rand = np.zeros((10,10)), np.zeros((10,10))
    acc_ridge, auc_ridge, n_test = np.zeros(10), np.zeros(10), np.zeros(10)
    t0 = time.time()

    for k, (train_idx, test_idx) in enumerate(StratifiedKFold(n_splits=10).split(X,y)):
        n_test[k] = len(test_idx)
        X_sel = select_features(X, y, train_idx)
        acc_ridge[k], auc_ridge[k] = ridge_baseline(X_sel, y, train_idx, test_idx)
        W = build_graph(X_sel, sex, site)
        T = chebyshev_polynomials(W)
        for s in range (n_seeds):
            W_rand = random_graph(W, seed=s)
            T_rand = chebyshev_polynomials(W_rand)
            acc_gcn[k, s], auc_gcn[k, s] = train_gcn(X_sel, T, y, train_idx, test_idx, seed=s)
            acc_rand[k, s], auc_rand[k, s] = train_gcn(X_sel, T_rand, y, train_idx, test_idx, seed=s)

        print(f"fold {k + 1} : ridge acc {acc_ridge[k]:.3f} auc {auc_ridge[k]:.3f} | GCN acc moy {acc_gcn[k].mean():.3f} auc moy {auc_gcn[k].mean():.3f} | aléatoire acc moy {acc_rand[k].mean():.3f} auc moy {auc_rand[k].mean():.3f} | {time.time() - t0:.0f}s")


    acc_gcn_glob   = (acc_gcn.mean(axis=1) * n_test).sum() / n_test.sum()
    acc_rand_glob   = (acc_rand.mean(axis=1) * n_test).sum() / n_test.sum()
    acc_ridge_glob = (acc_ridge * n_test).sum() / n_test.sum()
    print(f"Ridge : accuracy globale {acc_ridge_glob:.4f} | AUC moyenne {auc_ridge.mean():.4f}")
    print(f"GCN   : accuracy globale {acc_gcn_glob:.4f} | AUC moyenne {auc_gcn.mean():.4f}")
    print(f"Aléatoire : accuracy globale {acc_rand_glob:.4f} | AUC moyenne {auc_rand.mean():.4f}")


    np.savez("results/abide.npz", acc_gcn=acc_gcn, auc_gcn=auc_gcn,
             acc_rand=acc_rand, auc_rand=auc_rand,
             acc_ridge=acc_ridge, auc_ridge=auc_ridge, n_test=n_test)

