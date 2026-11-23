import torch


class ChebLayer(torch.nn.Module):

    def __init__(self, in_channels, out_channels, K=4):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.empty(K, in_channels, out_channels))
        for k in range(K):
            torch.nn.init.xavier_uniform_(self.weights[k])

    def forward(self, x, T):
        out = 0
        for k in range(self.weights.shape[0]):
            out += T[k] @ (x @ self.weights[k])

        return out


class GCN(torch.nn.Module):

    def __init__(self, in_channels, hidden=16, out_channels=2, K=4, dropout=0.3):
        super().__init__()
        self.conv1 = ChebLayer(in_channels=in_channels, out_channels=hidden, K=K)
        self.conv2 = ChebLayer(in_channels=hidden, out_channels=out_channels, K=K)
        self.dropout = torch.nn.Dropout(dropout)
        self.relu = torch.nn.ReLU()

    def forward(self, x, T):
        x = self.dropout(x)
        x = self.conv1(x, T)
        x = self.relu(x)
        x = self.dropout(x)
        return self.conv2(x,T)


if __name__ == "__main__":
    import math
    import numpy as np
    from src.graph import chebyshev_polynomials

    torch.manual_seed(0)
    W = np.array([[0, 2, 0], [2, 0, 1], [0, 1, 0]], dtype=float)
    T = torch.tensor(chebyshev_polynomials(W, K=4), dtype=torch.float)
    x = torch.randn(3, 5)
    model = GCN(in_channels=5)
    model.eval()
    print("Sortie du modèle :", tuple(model(x, T).shape))
    print("Nb de poids :", sum(p.numel() for p in model.parameters()))
    print("Poids dans la borne de Glorot :", model.conv1.weights.abs().max().item() <= math.sqrt(6 / (5 + 16)))
    signal = torch.tensor([[1.0], [0.0], [0.0]])
    for K in (2, 3):
        layer = ChebLayer(1, 1, K=K)
        print(f"K={K} : sortie en C =", round(layer(signal, T)[2].item(), 4))



