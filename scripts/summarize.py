import pandas as pd
from scipy.stats import wilcoxon

REF = "E1_gcn_population"


if __name__ == "__main__":
    df = pd.read_csv("results/results.csv")

    # Une valeur par (expérience, fold) : moyenne sur les graines (rien ne change pour les ridges)
    par_fold = df.groupby(["experiment", "fold"], as_index=False).agg(
        acc=("acc", "mean"), auc=("auc", "mean"), n_test=("n_test", "first"))

    # Trié par fold : Wilcoxon apparie le fold 1 avec le fold 1, etc.
    ref = par_fold[par_fold["experiment"] == REF].sort_values("fold")

    resume = []
    for nom in df["experiment"].unique():
        d = par_fold[par_fold["experiment"] == nom].sort_values("fold")

        acc_glob = (d["acc"] * d["n_test"]).sum() / d["n_test"].sum()
        acc_moy, acc_std = d["acc"].mean(), d["acc"].std()      # .std() de pandas : divise par n − 1
        auc_moy, auc_std = d["auc"].mean(), d["auc"].std()

        if nom != REF:
            p_acc = wilcoxon(d["acc"].to_numpy(), ref["acc"].to_numpy()).pvalue
            p_auc = wilcoxon(d["auc"].to_numpy(), ref["auc"].to_numpy()).pvalue
        else:
            p_acc = p_auc = None

        print(f"{nom:20s} | acc globale {acc_glob:.4f} | acc {acc_moy:.3f} ± {acc_std:.3f} | auc {auc_moy:.3f} ± {auc_std:.3f} | p_acc {f'{p_acc:.4f}' if p_acc is not None else '—'} | p_auc {f'{p_auc:.4f}' if p_auc is not None else '—'}")

        resume.append({"experiment": nom, "n_folds": len(d), "acc_globale": acc_glob,
                       "acc_moy": acc_moy, "acc_std": acc_std, "auc_moy": auc_moy, "auc_std": auc_std,
                       "p_acc_vs_E1": p_acc, "p_auc_vs_E1": p_auc})

    pd.DataFrame(resume).to_csv("results/summary.csv", index=False)
    print("Résumé sauvegardé : results/summary.csv")
