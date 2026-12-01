import numpy as np
import pandas as pd
from scipy import stats

REF = "E1_gcn_population"
K = 10  # nombre de folds


def t_test_corrige(a, b):
    """t-test apparié corrigé de Nadeau & Bengio (2003). a, b : forme (10,), une valeur par fold.
    La correction 1/(K-1) = n_test/n_train tient compte des folds qui partagent leurs sujets d'entraînement."""
    diff = a - b                                         # forme (10,)
    s2 = np.var(diff, ddof=1)                            # divise par K − 1
    t = diff.mean() / np.sqrt((1 / K + 1 / (K - 1)) * s2)
    return 2 * stats.t.sf(abs(t), df=K - 1)              # loi de Student à K − 1 = 9 degrés de liberté, bilatéral


if __name__ == "__main__":
    df = pd.read_csv("results/results.csv")

    # Une valeur par (expérience, fold) : moyenne sur les graines (rien ne change pour les ridges)
    par_fold = df.groupby(["experiment", "fold"], as_index=False).agg(
        acc=("acc", "mean"), auc=("auc", "mean"), n_test=("n_test", "first"))

    # Trié par fold : le test apparie le fold 1 avec le fold 1, etc.
    ref = par_fold[par_fold["experiment"] == REF].sort_values("fold")

    resume = []
    for nom in df["experiment"].unique():
        d = par_fold[par_fold["experiment"] == nom].sort_values("fold")

        acc_glob = (d["acc"] * d["n_test"]).sum() / d["n_test"].sum()
        acc_moy, acc_std = d["acc"].mean(), d["acc"].std()      # .std() de pandas : divise par n − 1
        auc_moy, auc_std = d["auc"].mean(), d["auc"].std()

        if nom != REF:
            p_acc = t_test_corrige(d["acc"].to_numpy(), ref["acc"].to_numpy())
            p_auc = t_test_corrige(d["auc"].to_numpy(), ref["auc"].to_numpy())
        else:
            p_acc = p_auc = None

        print(f"{nom:20s} | acc globale {acc_glob:.4f} | acc {acc_moy:.3f} ± {acc_std:.3f} | auc {auc_moy:.3f} ± {auc_std:.3f} | p_acc {f'{p_acc:.4f}' if p_acc is not None else '—'} | p_auc {f'{p_auc:.4f}' if p_auc is not None else '—'}")

        resume.append({"experiment": nom, "n_folds": len(d), "acc_globale": acc_glob,
                       "acc_moy": acc_moy, "acc_std": acc_std, "auc_moy": auc_moy, "auc_std": auc_std,
                       "p_acc_vs_E1": p_acc, "p_auc_vs_E1": p_auc})

    pd.DataFrame(resume).to_csv("results/summary.csv", index=False)
    print("Résumé sauvegardé : results/summary.csv")
