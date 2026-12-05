"""Warm-up: PageRank vs in-degree on SNAP web-Stanford (281,903 pages, 2.3M links)."""
import gzip
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr, kendalltau

from searchengine import pagerank

PATH = Path(__file__).resolve().parent / "data" / "raw" / "web-Stanford.txt.gz"


def load_web_stanford(path=PATH):
    src, dst = [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            a, b = line.split()
            src.append(int(a)); dst.append(int(b))
    src, dst = np.array(src), np.array(dst)
    ids, inv = np.unique(np.r_[src, dst], return_inverse=True)
    s, d = inv[: len(src)], inv[len(src):]
    n = len(ids)
    A = sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(n, n))
    A.data[:] = 1  # drop duplicate links
    return A, ids


def analyse(A, ids, alpha=0.85, n_show=8):
    pr, it = pagerank(A, alpha)
    indeg = np.asarray(A.sum(axis=0)).ravel()
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    rho = spearmanr(pr, indeg)[0]
    top = 1000
    t_pr, t_in = set(np.argsort(-pr)[:top]), set(np.argsort(-indeg)[:top])
    r_pr = (-pr).argsort().argsort() + 1
    r_in = (-indeg).argsort(kind="stable").argsort() + 1
    gap = np.log(r_in) - np.log(r_pr)
    AT = A.T.tocsr()

    def row(i):
        srcs = AT[i].indices
        return {"page_id": int(ids[i]), "pagerank_rank": int(r_pr[i]), "indegree_rank": int(r_in[i]),
                "in_degree": int(indeg[i]),
                "best_linker_PR_rank": int(r_pr[srcs].min()) if len(srcs) else None,
                "mean_outdeg_of_linkers": float(outdeg[srcs].mean()) if len(srcs) else 0.0}
    return {"pages": A.shape[0], "links": int(A.nnz), "iterations": it,
            "dangling_share": float((outdeg == 0).mean()),
            "spearman_pr_vs_indegree": float(rho),
            "top1000_overlap": len(t_pr & t_in) / top,
            "pr_much_higher": [row(i) for i in np.argsort(-gap)[:n_show]],
            "indegree_much_higher": [row(i) for i in np.argsort(gap)[:n_show]]}, pr, indeg


if __name__ == "__main__":
    A, ids = load_web_stanford()
    res, pr, indeg = analyse(A, ids)
    for k, v in res.items():
        print(k, v)
