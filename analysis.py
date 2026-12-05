"""Measures and investigations for the brief, one function per item.
The notebook calls these; every number in the presentation comes from here."""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau, spearmanr

from searchengine import Engine, add_link_farm, adaptive_weight, hits, pagerank, personalized_pagerank

METHODS = ["bm25", "tfidf", "indegree", "pagerank", "hits", "human"]

# ---------------------------------------------------------------- relevance

def load_judgements(path="eval/judgements.csv"):
    """{judge: {query: {title: 0/1}}} for every judge column that has been filled in."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    judges = [c for c in rows[0] if c.startswith("judge_")]
    out = {}
    for j in judges:
        if all(r[j].strip() == "" for r in rows):
            continue  # column not filled in yet
        d = defaultdict(dict)
        for r in rows:
            if r[j].strip() != "":
                d[r["query"]][r["title"]] = int(r[j])
        out[j] = dict(d)
    return out


def judgement_coverage(path="eval/judgements.csv"):
    """Return each judge's filled-label count and whether every pooled row is labeled."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    judges = [c for c in rows[0] if c.startswith("judge_")]
    return {
        judge: {
            "labeled": sum(bool(row[judge].strip()) for row in rows),
            "expected": len(rows),
            "complete": all(row[judge].strip() for row in rows),
        }
        for judge in judges
    }


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement(judgements):
    js = list(judgements)
    if len(js) < 2:
        return None
    A, B = judgements[js[0]], judgements[js[1]]
    pairs = [(A[q][t], B[q][t]) for q in A for t in A[q] if t in B.get(q, {})]
    a, b = zip(*pairs)
    return {"pairs": len(pairs), "raw_agreement": float(np.mean(np.array(a) == np.array(b))),
            "cohen_kappa": float(cohen_kappa(a, b))}


def results_for(engine: Engine, queries, method, k=10, **kw):
    return {q: [engine.col.titles[d] for d, _ in engine.search(q, method, k=k, **kw)] for q in queries}


def precision_at_k(results, qrels, k=10):
    """Mean P@k; an unjudged page counts as not relevant (and is reported)."""
    ps, unjudged = {}, 0
    for q, titles in results.items():
        rel = qrels[q]
        unjudged += sum(t not in rel for t in titles[:k])
        ps[q] = sum(rel.get(t, 0) for t in titles[:k]) / k
    return float(np.mean(list(ps.values()))), ps, unjudged

# ---------------------------------------------------------------- click model

def simulate_clicks(results, qrels, n_users=10_000, eta=1.0, p_click_rel=0.9, p_click_nonrel=0.1,
                    seed=0, k=10):
    """Position-based click model. A user looks at rank r with probability 1/r**eta
    (independently of the other ranks), clicks a relevant page she looked at with
    probability p_click_rel and a non-relevant one with p_click_nonrel, and stops at the
    first relevant click. Returns per-ranking: success rate (found something relevant),
    mean rank of the first relevant click, and wasted clicks per user."""
    rng = np.random.default_rng(seed)
    exam = 1 / np.arange(1, k + 1) ** eta
    succ, first, wasted = [], [], []
    for q, titles in results.items():
        rel = np.array([qrels[q].get(t, 0) for t in titles[:k]] + [0] * (k - len(titles[:k])))
        look = rng.random((n_users, k)) < exam
        click = look & (rng.random((n_users, k)) < np.where(rel == 1, p_click_rel, p_click_nonrel))
        good = click & (rel == 1)
        found = good.any(axis=1)
        first_rank = np.where(found, good.argmax(axis=1) + 1, np.nan)
        # wasted clicks: non-relevant clicks before stopping
        stop = np.where(found, good.argmax(axis=1), k)
        before = np.arange(k)[None, :] < stop[:, None]
        wasted.append((click & (rel == 0) & before).sum(axis=1).mean())
        succ.append(found.mean())
        first.append(np.nanmean(first_rank) if found.any() else np.nan)
    return {"success": float(np.mean(succ)), "first_relevant_rank": float(np.nanmean(first)),
            "wasted_clicks": float(np.mean(wasted))}

# ---------------------------------------------------------------- known-item search

def known_item(engine: Engine, methods=METHODS, max_tokens=2, **kw):
    """Query = an article's own title; where does that article land? Needs no judges."""
    from searchengine import tokenize
    col = engine.col
    items = [i for i, t in enumerate(col.titles) if 1 <= len(tokenize(t)) <= max_tokens and "(" not in t]
    out = {}
    for m in methods:
        ranks = []
        for i in items:
            r = [d for d, _ in engine.search(col.titles[i], m, k=engine.pool, **kw)]
            ranks.append(r.index(i) + 1 if i in r else 10**6)
        a = np.array(ranks)
        out[m] = {"MRR": float((1 / a).mean()), "top1": float((a == 1).mean()), "top10": float((a <= 10).mean())}
    return out, len(items)

# ---------------------------------------------------------------- alpha

def alpha_sweep(A, alphas=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99)):
    indeg = np.asarray(A.sum(axis=0)).ravel()
    base, _ = pagerank(A, 0.85)
    rows = []
    for a in alphas:
        pr, it = pagerank(A, a)
        top = set(np.argsort(-pr)[:100])
        rows.append({"alpha": a, "iterations": it,
                     "spearman_vs_indegree": spearmanr(pr, indeg)[0],
                     "kendall_vs_alpha_0.85": kendalltau(pr, base)[0],
                     "top100_overlap_with_0.85": len(top & set(np.argsort(-base)[:100])) / 100})
    return rows


def pr_vs_indegree(A, titles, alpha=0.85, n=10):
    """Pages where PageRank rank and in-degree rank disagree most, with the reason:
    who links to them (mean PageRank of in-linking pages, their out-degree)."""
    pr, _ = pagerank(A, alpha)
    indeg = np.asarray(A.sum(axis=0)).ravel()
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    r_pr = (-pr).argsort().argsort() + 1
    r_in = (-indeg).argsort(kind="stable").argsort() + 1
    gap = np.log(r_in) - np.log(r_pr)          # >0: PageRank ranks it much higher
    AT = A.T.tocsr()

    def describe(i):
        src = AT[i].indices
        return {"page": titles[i], "pagerank_rank": int(r_pr[i]), "indegree_rank": int(r_in[i]),
                "in_degree": int(indeg[i]),
                "mean_PR_of_linkers_x1e4": float(pr[src].mean() * 1e4) if len(src) else 0.0,
                "mean_outdeg_of_linkers": float(outdeg[src].mean()) if len(src) else 0.0,
                "top_linkers": [titles[j] for j in src[np.argsort(-pr[src])][:3]]}
    up = [describe(i) for i in np.argsort(-gap)[:n]]
    down = [describe(i) for i in np.argsort(gap)[:n]]
    return up, down, spearmanr(pr, indeg)[0]

# ---------------------------------------------------------------- hubs and authorities

def hubs_and_authorities(A, titles, categories, n=15):
    hub, auth = hits(A)
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    indeg = np.asarray(A.sum(axis=0)).ravel()
    th, ta = np.argsort(-hub)[:n], np.argsort(-auth)[:n]
    row = lambda i: {"page": titles[i], "hub": float(hub[i]), "authority": float(auth[i]),
                     "out_degree": int(outdeg[i]), "in_degree": int(indeg[i]),
                     "category": (categories[i] or ["?"])[0]}
    is_overview = lambda t: t.startswith(("List of", "Timeline", "History of", "Geography of")) or \
        t.endswith(("century", "s")) and False
    stats = {
        "median_outdeg_top50_hubs": float(np.median(outdeg[np.argsort(-hub)[:50]])),
        "median_outdeg_all": float(np.median(outdeg)),
        "median_indeg_top50_auth": float(np.median(indeg[np.argsort(-auth)[:50]])),
        "median_indeg_all": float(np.median(indeg)),
        "spearman_hub_vs_outdeg": float(spearmanr(hub, outdeg)[0]),
        "spearman_auth_vs_indeg": float(spearmanr(auth, indeg)[0]),
        "lists_in_top50_hubs": int(sum(titles[i].startswith(("List of", "Timeline")) for i in np.argsort(-hub)[:50])),
        "lists_in_collection": int(sum(t.startswith(("List of", "Timeline")) for t in titles)),
    }
    return [row(i) for i in th], [row(i) for i in ta], stats

# ---------------------------------------------------------------- link farms

def farm_experiment(engine: Engine, query, target, sizes=(0, 1, 2, 5, 10, 20, 50, 100, 200, 500),
                    methods=("bm25", "pagerank", "hits", "indegree", "trustrank", "human"), back_links=True):
    """Rank of `target` for `query` as the farm grows. The engine is restored afterwards."""
    col = engine.col
    rows = []
    for k in sizes:
        A, n = add_link_farm(col, target, k, back_links)
        engine.set_graph(A, engine.alpha)
        # TrustRank: jumps land only on the original collection, never on new pages
        trust = np.r_[np.ones(col.n), np.zeros(n - col.n)]
        tr = personalized_pagerank(A, trust, engine.alpha)
        row = {"farm_pages": k}
        for m in methods:
            if m == "trustrank":
                saved = engine.pr
                engine.pr = tr
                row[m] = engine.rank_of(query, target, "pagerank")
                engine.pr = saved
            else:
                row[m] = engine.rank_of(query, target, m)
        rows.append(row)
    engine.set_graph(engine.A, engine.alpha)
    return rows


def farm_needed(rows, method, top=10):
    for r in rows:
        if r[method] is not None and r[method] <= top:
            return r["farm_pages"]
    return None
