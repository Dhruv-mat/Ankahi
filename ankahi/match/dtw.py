"""Subsequence-tolerant, length-normalised DTW on frame features (pure numpy, batched over the bank).

Distance between frames = 1 - cosine (rows are L2-normalised first).

One direction ("q -> r"): every frame of the row sequence is matched exactly once, columns may be
entered and left anywhere (free start / free end = subsequence-tolerant), steps
    D[i, j] = C[i, j] + min(D[i-1, j], D[i-1, j-1], D[i-1, j-2])
so the path length is always len(rows) and the normalised cost is min_j D[-1, j] / len(rows).
The row sequence may be any amount slower than the column one and at most 2x faster.

`sym_dtw` averages both directions (q -> r and r -> q), so the parts of the enrolled phrase the
query does not cover are also penalised. Similarity = 1 - mean normalised cost (higher = better).
Each row update is one vectorised op over (bank x columns), so a 30-90 example bank is a few ms.
"""

from __future__ import annotations

import numpy as np


def l2norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def _pad(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lens = np.array([s.shape[0] for s in seqs])
    out = np.zeros((len(seqs), int(lens.max()), seqs[0].shape[1]), dtype=np.float32)
    for k, s in enumerate(seqs):
        out[k, : s.shape[0]] = s
    return out, lens


def _rows_cost(C: np.ndarray, row_lens: np.ndarray, col_lens: np.ndarray) -> np.ndarray:
    """C: (B, R, K) frame distances (rows x columns). Returns (B,) normalised subsequence cost."""
    B, R, K = C.shape
    C = C.copy()
    pad = np.arange(K)[None, :] >= col_lens[:, None]  # (B, K) padded columns
    C[np.broadcast_to(pad[:, None, :], C.shape)] = np.inf
    D = C[:, 0, :].copy()  # free start
    out = np.full(B, np.inf)
    done = row_lens == 1
    if done.any():
        out[done] = D[done].min(axis=1)
    for i in range(1, R):
        prev = D
        m = prev.copy()
        m[:, 1:] = np.minimum(m[:, 1:], prev[:, :-1])
        m[:, 2:] = np.minimum(m[:, 2:], prev[:, :-2])
        D = C[:, i, :] + m
        fin = row_lens == i + 1
        if fin.any():
            out[fin] = D[fin].min(axis=1)  # free end
    return out / row_lens


def dtw_cost(rows: np.ndarray, cols: np.ndarray) -> float:
    """One-direction normalised cost (rows fully matched, columns subsequence). Inputs T x D."""
    a, b = l2norm(rows), l2norm(cols)
    C = 1.0 - a @ b.T
    return float(_rows_cost(C[None], np.array([len(a)]), np.array([len(b)]))[0])


def sym_dtw(query: np.ndarray, refs: list[np.ndarray]) -> np.ndarray:
    """Similarity (1 - mean of both directions' normalised cost) of `query` (Tq x D) to each ref."""
    if not refs:
        return np.zeros(0)
    q = l2norm(query)
    R, lens = _pad([l2norm(r) for r in refs])
    C = 1.0 - np.matmul(R, q.T).transpose(0, 2, 1)  # (B, Tq, Tr)
    B = len(refs)
    qlen = np.full(B, len(q))
    d_qr = _rows_cost(C, qlen, lens)
    d_rq = _rows_cost(np.ascontiguousarray(C.transpose(0, 2, 1)), lens, qlen)
    return 1.0 - 0.5 * (d_qr + d_rq)


def naive_dtw_cost(rows: np.ndarray, cols: np.ndarray) -> float:
    """Reference implementation of `dtw_cost` with explicit loops (tests only)."""
    a, b = l2norm(rows), l2norm(cols)
    C = 1.0 - a @ b.T
    R, K = C.shape
    D = np.full((R, K), np.inf)
    D[0] = C[0]
    for i in range(1, R):
        for j in range(K):
            best = D[i - 1, j]
            if j >= 1:
                best = min(best, D[i - 1, j - 1])
            if j >= 2:
                best = min(best, D[i - 1, j - 2])
            D[i, j] = C[i, j] + best
    return float(D[-1].min() / R)
