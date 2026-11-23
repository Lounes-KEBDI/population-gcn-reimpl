import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh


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


def lambda_max(W):
    L = laplacian(W, normed=True)
    eigen_value = eigsh(L , k=1, which='LM')
    return np.max(eigen_value[0])

def chebyshev_polynomials(W, K=4):
    N = W.shape[0]
    L = laplacian(W, normed=True)
    I = np.eye(N)
    lmax = lambda_max(W)
    L_scaled = (2/ lmax) * L - I
    T = [I, L_scaled]
    for k in range(2, K):
        T_k = 2 * (L_scaled @ T[k-1]) - T[k-2]
        T.append(T_k)
    return np.stack(T)

def random_graph(W, seed):
    N = W.shape[0]
    i, j = np.triu_indices(N, k=1)
    poids = W[i, j]
    poids = poids[poids > 0]
    rng = np.random.default_rng(seed)
    pos = rng.choice(len(i), size=len(poids), replace=False)
    W_rand = np.zeros((N, N))
    W_rand[i[pos], j[pos]] = poids
    return W_rand + np.transpose(W_rand)


if __name__ == "__main__":
    x = np.array([[1, 2, 3, 4], [1, 3, 2, 4], [3, 1, 4, 2]], dtype=float)
    sex = np.array([1, 1, 2])
    site = np.array(['A', 'B', 'A'])
    print("Phénotypique :\n", phenotypic_graph(sex, site))
    print("Similarité :\n", np.round(similarity_graph(x), 3))
    print("W :\n", np.round(build_graph(x, sex, site), 3))

    W5 = np.array([[0, 2, 0], [2, 0, 1], [0, 1, 0]], dtype=float)
    print("L (exemple §5) :\n", np.round(laplacian(W5, normed=True), 2))
    print("lambda_max :", round(float(lambda_max(W5)), 3))

    T = chebyshev_polynomials(W5, K=4)
    print("Forme de T :", T.shape)
    for k in range(4):
        print(f"T{k} :\n", np.round(T[k], 2))

    W_rand = random_graph(W5, seed=0)
    print("Graphe aléatoire :\n", W_rand)
    print("Symétrique :", np.allclose(W_rand, W_rand.T), "| diagonale nulle :", np.all(np.diag(W_rand) == 0))
    print("Mêmes poids :", np.sort(W_rand[W_rand > 0]), "contre", np.sort(W5[W5 > 0]))


