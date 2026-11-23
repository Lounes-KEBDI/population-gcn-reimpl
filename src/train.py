import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from src.model import GCN

def train_gcn (X_sel, T, y, train_idx, test_idx, seed, epochs=150, lr=0.005, decay=5e-4):
    X_norm = X_sel / X_sel.sum(axis=1, keepdims=True)
    x =torch.tensor(X_norm, dtype=torch.float)
    T = torch.tensor(T, dtype=torch.float)
    y01 = torch.tensor((y - 1), dtype=int)

    torch.manual_seed(seed)
    model = GCN(in_channels= x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):

        model.train()
        model.zero_grad()
        out = model(x,T)
        perte_ce = F.cross_entropy(out[train_idx], y01[train_idx])
        l2 = sum((p ** 2).sum() for p in model.conv1.parameters()) / 2
        loss = perte_ce + decay * l2

        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        prob = F.softmax(model(x, T), dim=1)
    pred = prob.argmax(dim=1)
    acc = (pred[test_idx] == y01[test_idx]).float().mean().item()
    auc = roc_auc_score(y01[test_idx], prob[test_idx, 1])
    return acc, auc


if __name__ == "__main__":
    import time
    from sklearn.model_selection import StratifiedKFold
    from src.datasets.abide import load_abide
    from src.features import compute_features, select_features
    from src.graph import build_graph, chebyshev_polynomials

    abide = load_abide('data')
    X = compute_features(abide.rois_ho)
    y = abide.phenotypic['DX_GROUP'].to_numpy()
    sex = abide.phenotypic['SEX'].to_numpy()
    site = abide.phenotypic['SITE_ID'].to_numpy()
    train_idx, test_idx = next(StratifiedKFold(n_splits=10).split(X, y))
    X_sel = select_features(X, y, train_idx)
    T = chebyshev_polynomials(build_graph(X_sel, sex, site))
    t0 = time.time()
    acc, auc = train_gcn(X_sel, T, y, train_idx, test_idx, seed=0)
    print(f"fold 1, graine 0 : accuracy {acc:.3f} | AUC {auc:.3f} | {time.time() - t0:.1f}s")


