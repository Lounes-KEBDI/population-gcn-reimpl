from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
from sklearn.model_selection import StratifiedKFold
from src.datasets.abide import load_abide
from src.features import compute_features, select_features


def ridge_baseline(X_sel, y, train_idx, test_idx, alpha=1.0):
    clf = RidgeClassifier(alpha=alpha)
    clf.fit(X_sel[train_idx], y[train_idx])

    y_pred = clf.predict(X_sel[test_idx])
    scores = clf.decision_function(X_sel[test_idx])

    acc = accuracy_score(y[test_idx], y_pred)
    auc = roc_auc_score(y[test_idx], scores)

    return acc, auc

def ridge_tuned(X, X_sel, y, train_idx, test_idx, augment=None):
    alphas = np.logspace(-5, 5, 21)
    scores = np.zeros((5, 21))

    for i, (part_train, part_val) in enumerate(StratifiedKFold(5).split(X[train_idx], y[train_idx])):
        part_train = train_idx[part_train]
        part_val = train_idx[part_val]
        X_part = select_features(X, y, part_train)
        if augment :
            X_part = augment(X_part)

        for j, alpha in enumerate(alphas):
            clf = RidgeClassifier(alpha=alpha)
            clf.fit(X_part[part_train], y[part_train])

            scores[i,j] = clf.score(X_part[part_val], y[part_val])

    alpha_best = alphas[np.argmax(scores.mean(axis=0))]

    if augment:
        X_final = augment(X_sel)
    else :
        X_final = X_sel
    acc, auc = ridge_baseline(X_final, y, train_idx, test_idx, alpha=alpha_best)

    return acc, auc, alpha_best

if __name__ == "__main__":

    abide = load_abide('data')
    X = compute_features(abide.rois_ho)
    y = abide.phenotypic['DX_GROUP'].to_numpy()

    skf = StratifiedKFold(n_splits=10)
    n_correct = 0
    aucs = []

    for k, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_sel = select_features(X, y, train_idx)
        acc, auc = ridge_baseline(X_sel, y, train_idx, test_idx)
        n_correct += round(acc * len(y[test_idx]))
        aucs.append(auc)
        print(f"fold {k + 1} : test {len(test_idx)} sujets | accuracy {acc:.3f} | AUC {auc:.3f}")

    print(f"Accuracy globale : {n_correct / len(y):.4f}")
    print(f"AUC moyenne : {np.mean(aucs):.4f}")





