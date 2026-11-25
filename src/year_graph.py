"""Cayley-graph encoder over a set of L annual embeddings (Ulanovski et al. 2026,
arXiv 2603.22665, "Inter-Layer Geometry"), with years standing in for LLM layers.

The L input vectors sit on nodes of the Cayley graph of SL(2, Z_n) (generators
A=[[1,1],[0,1]], B=[[1,0],[1,1]] and inverses, left-multiplication, 4-regular,
undirected), n the smallest with |V_n| >= L.  Spare nodes are virtual and start
as zeros.  GIN message passing, then mean-pool over the REAL nodes only.
Controls: "fc" (complete graph) and "none" (no edges = DeepSet).
The output Linear starts at zero, so an untrained encoder is an exact no-op.
"""
import numpy as np
import torch
import torch.nn as nn


def _primes(n):
    return [p for p in range(2, n + 1) if n % p == 0 and all(p % q for q in range(2, p))]


def cayley_size(n: int) -> int:
    """|SL(2, Z_n)| = n^3 * prod_{p|n} (1 - 1/p^2), kept in integers."""
    v = n ** 3
    for p in _primes(n):
        v = v // (p * p) * (p * p - 1)
    return v


def smallest_cayley_n(L: int) -> int:
    n = 2
    while cayley_size(n) < L:
        n += 1
    return n


def cayley_sl2(n: int) -> np.ndarray:
    """(V,V) symmetric 0/1 adjacency of the SL(2,Z_n) Cayley graph, zero diagonal."""
    els = [(a, b, c, d) for a in range(n) for b in range(n) for c in range(n)
           for d in range(n) if (a * d - b * c) % n == 1]
    idx = {e: i for i, e in enumerate(els)}
    gens = [(1, 1, 0, 1), (1, n - 1, 0, 1), (1, 0, 1, 1), (1, 0, n - 1, 1)]
    adj = np.zeros((len(els), len(els)), dtype=np.uint8)
    for (a, b, c, d), i in idx.items():
        for (p, q, r, s) in gens:  # g @ M
            j = idx[((p * a + q * c) % n, (p * b + q * d) % n,
                     (r * a + s * c) % n, (r * b + s * d) % n)]
            if j != i:
                adj[i, j] = adj[j, i] = 1
    return adj


def year_graph_adjacency(kind: str, L: int, seed: int = 0):
    """-> (adj (V,V) float32, real_idx (L,) int64: graph node of each input, in order)."""
    if kind == "cayley":
        adj = cayley_sl2(smallest_cayley_n(L))
        real = np.random.default_rng(seed).permutation(adj.shape[0])[:L]
    elif kind == "fc":
        adj, real = 1 - np.eye(L), np.arange(L)
    elif kind == "none":
        adj, real = np.zeros((L, L)), np.arange(L)
    else:
        raise ValueError(f"unknown graph kind {kind!r}")
    return adj.astype(np.float32), real.astype(np.int64)


class YearGraphEncoder(nn.Module):
    """(batch, L, d_in) -> (batch, out_dim); exactly 0 at init."""

    def __init__(self, d_in, L, kind="cayley", hidden=128, out_dim=64, layers=2,
                 dropout=0.2, pos=True, seed=0):
        super().__init__()
        adj, real = year_graph_adjacency(kind, L, seed)
        self.register_buffer("adj", torch.from_numpy(adj))
        self.register_buffer("real_idx", torch.from_numpy(real))
        self.hidden = hidden
        self.proj = nn.Linear(d_in, hidden)
        self.pos = nn.Parameter(torch.randn(L, hidden) * 0.02) if pos else None
        self.eps = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(layers)])
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(hidden, hidden), nn.GELU()) for _ in range(layers)])
        self.out = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        z = self.proj(x)
        if self.pos is not None:
            z = z + self.pos
        h = z.new_zeros(x.shape[0], self.adj.shape[0], self.hidden)  # virtual nodes = 0
        h[:, self.real_idx] = z
        for eps, mlp in zip(self.eps, self.mlps):  # plain GIN, no residual
            h = mlp((1 + eps) * h + torch.matmul(self.adj, h))
        return self.out(h[:, self.real_idx].mean(1))
