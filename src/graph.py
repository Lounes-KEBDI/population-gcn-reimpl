import numpy as np
from scipy.spatial.distance import pdist, squareform


def phenotypic_graph(sex, site):
    table_sex = sex[: , np.newaxis] == sex[np.newaxis, :]
    table_site = site[: , np.newaxis] == site[np.newaxis, :]
    res = table_sex.astype(int) + table_site.astype(int)
    np.fill_diagonal(res, 0)
    return res


def similarity_graph(x):
    dist = squareform(pdist(x, metric='correlation'))
    sigma = np.mean(dist)
    return np.exp(- dist **2 / (2 * sigma **2))


def build_graph(x, sex, site):
    return similarity_graph(x) * phenotypic_graph(sex, site)


if __name__ == "__main__":
    x = np.array([[1, 2, 3, 4], [1, 3, 2, 4], [3, 1, 4, 2]], dtype=float)
    sex = np.array([1, 1, 2])
    site = np.array(['A', 'B', 'A'])
    print("Phénotypique :\n", phenotypic_graph(sex, site))
    print("Similarité :\n", np.round(similarity_graph(x), 3))
    print("W :\n", np.round(build_graph(x, sex, site), 3))
