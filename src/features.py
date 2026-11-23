from nilearn.connectome import ConnectivityMeasure
import numpy as np
from src.datasets.abide import load_abide
from sklearn.feature_selection import RFE
from sklearn.linear_model import RidgeClassifier

def compute_features(timeseries):
    connectivity = ConnectivityMeasure(kind='correlation')
    matrices = connectivity.fit_transform(timeseries)
    idx = np.triu_indices(matrices.shape[1], k=1)
    return np.arctanh(matrices[:, idx[0], idx[1]])


def select_features(X, y, train_idx, n_features=2000):
    selecteur = RFE(RidgeClassifier(), n_features_to_select=n_features, step=100)
    selecteur.fit(X[train_idx], y[train_idx])
    return selecteur.transform(X)

if __name__ == "__main__":

    abide = load_abide('data')
    X = compute_features(abide.rois_ho)

    print("Forme de X :", X.shape)
    print("Au moins un NaN :", np.isnan(X).any())
    print("Au moins un infini :", np.isinf(X).any())

