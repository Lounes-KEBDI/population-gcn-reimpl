from nilearn.connectome import ConnectivityMeasure
import numpy as np
from src.datasets.abide import load_abide


def compute_features(timeseries):
    connectivity = ConnectivityMeasure(kind='correlation')
    matrices = connectivity.fit_transform(timeseries)
    idx = np.triu_indices(matrices.shape[1], k=1)
    return np.arctanh(matrices[:, idx[0], idx[1]])


if __name__ == "__main__":

    abide = load_abide('data')
    X = compute_features(abide.rois_ho)

    print("Forme de X :", X.shape)
    print("Au moins un NaN :", np.isnan(X).any())
    print("Au moins un infini :", np.isinf(X).any())

