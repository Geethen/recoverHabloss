"""NumPy versions of the three faiss C++ helpers the pip faiss-cpu 1.16 wheel does not have yet
(faiss/utils/distances.cpp:1025-1110 of facebookresearch/faiss main): accumulate_cluster_sums,
accumulate_removal_stats, update_removal_axes. Ported line by line from that C++; `faiss.swig_ptr` is
made the identity so the e_means code, which passes pointers, passes the arrays themselves."""
import numpy as np, faiss

def accumulate_cluster_sums(d, n, k, x, labels, sums):
    for i in range(n):
        a = labels[i]
        sums[a, :d] += x[i]
        sums[a, d] += 1

def accumulate_removal_stats(d, n, k, x, labels, d1, d2, centroids, axes, stats):
    for i in range(n):
        a = labels[i]
        y = x[i] - centroids[a]
        p = np.float32(y @ axes[a])
        stats[a, :d] += p * y
        margin = d2[i] - d1[i]
        stats[a, d] += margin if np.isfinite(margin) else 0

def update_removal_axes(d, n, ids, weight, batch, axis, axes):
    for a in ids[:n]:
        u = axis[a]
        u[:d] += np.float32(weight) * batch[a, :d]
        norm = np.sqrt((u[:d].astype("float64") ** 2).sum())
        if norm > 0:
            axes[a] = u[:d] / norm
        batch[a, :] = 0

faiss.swig_ptr = lambda a: a
faiss.accumulate_cluster_sums = accumulate_cluster_sums
faiss.accumulate_removal_stats = accumulate_removal_stats
faiss.update_removal_axes = update_removal_axes
