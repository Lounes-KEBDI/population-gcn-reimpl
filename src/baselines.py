from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
from sklearn.model_selection import StratifiedKFold
from src.datasets.abide import load_abide
from src.features import compute_features, select_features


def ridge_baseline(X_sel, y, train_idx, test_idx):
    clf = RidgeClassifier()
    clf.fit(X_sel[train_idx], y[train_idx])

    y_pred = clf.predict(X_sel[test_idx])
    scores = clf.decision_function(X_sel[test_idx])

    acc = accuracy_score(y[test_idx], y_pred)
    auc = roc_auc_score(y[test_idx], scores)

    return acc, auc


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





