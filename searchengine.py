"""A small search engine over the Wikispeedia collection (AIM608 mini project 2).

Pieces, in the order the brief lists them:
  Collection  -> load_collection()      4,604 Wikipedia articles, their text and links
  Index       -> InvertedIndex          word -> {page: count}
  Text score  -> InvertedIndex.bm25()   BM25 (Robertson/Sparck Jones), also tfidf_cosine()
  Links       -> pagerank(), hits()     power iteration on the directed link graph
  Combined    -> Engine.search()        text score blended with a link prior (formula below)
  Link farm   -> add_link_farm()        k fake pages that exist only to point at one target

Everything is plain numpy/scipy so every number can be traced to code here.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "wikispeedia"

# ----------------------------------------------------------------------------
# Collection
# ----------------------------------------------------------------------------

def pretty(name: str) -> str:
    """URL-encoded Wikispeedia name -> readable title."""
    return unquote(name).replace("_", " ")


def _read_tsv(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and not line.startswith("#"):
                yield line.split("\t")


def _clean_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s == "#copyright" or s == "Enlarge":
            continue
        if s.startswith("2007 Schools Wikipedia Selection") or s.startswith("Related subjects"):
            continue
        lines.append(s)
    # the first remaining line is the title; image captions are often repeated twice
    out, prev = [], None
    for s in lines[1:]:
        if s != prev:
            out.append(s)
        prev = s
    return " ".join(out)


@dataclass
class Collection:
    names: list[str]                 # URL-encoded ids, index = node id
    titles: list[str]                # readable titles
    texts: list[str]                 # cleaned article text
    categories: list[list[str]]      # e.g. ["Geography.Rivers"]
    edges: list[tuple[int, int]]     # directed links (src, dst), deduplicated
    id_of: dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.names)

    def adjacency(self, n: int | None = None, extra_edges=()) -> sp.csr_matrix:
        n = n or self.n
        e = list(self.edges) + list(extra_edges)
        rows = np.fromiter((s for s, _ in e), int, len(e))
        cols = np.fromiter((d for _, d in e), int, len(e))
        return sp.csr_matrix((np.ones(len(e)), (rows, cols)), shape=(n, n))


def load_collection(data_dir: Path = DATA) -> Collection:
    g = data_dir / "wikispeedia_paths-and-graph"
    names = [r[0] for r in _read_tsv(g / "articles.tsv")]
    id_of = {nm: i for i, nm in enumerate(names)}
    texts = []
    for nm in names:
        p = data_dir / "plaintext_articles" / f"{nm}.txt"
        texts.append(_clean_text(p.read_text(encoding="utf-8", errors="ignore")) if p.exists() else "")
    cats = [[] for _ in names]
    for nm, c in _read_tsv(g / "categories.tsv"):
        if nm in id_of:
            cats[id_of[nm]].append(c.removeprefix("subject."))
    edges = sorted({(id_of[a], id_of[b]) for a, b in _read_tsv(g / "links.tsv")
                    if a in id_of and b in id_of and a != b})
    return Collection(names, [pretty(x) for x in names], texts, cats, edges, id_of)


def human_visits(col: Collection, data_dir: Path = DATA) -> np.ndarray:
    """How often players of the Wikispeedia game passed THROUGH each page on the way to a
    target (finished + unfinished games). Start and target pages are excluded, because the
    game assigns them, so they say nothing about where people choose to go. Back-clicks
    '<' are skipped."""
    g = data_dir / "wikispeedia_paths-and-graph"
    visits = np.zeros(col.n)
    for fname in ("paths_finished.tsv", "paths_unfinished.tsv"):
        for row in _read_tsv(g / fname):
            steps = [s for s in row[3].split(";") if s != "<"]
            inner = steps[1:-1] if fname == "paths_finished.tsv" else steps[1:]
            target = steps[-1] if fname == "paths_finished.tsv" else row[4]
            for s in inner:
                if s == target:
                    continue
                i = col.id_of.get(s)
                if i is not None:
                    visits[i] += 1
    return visits

# ----------------------------------------------------------------------------
# Index and text relevance
# ----------------------------------------------------------------------------

STOPWORDS = set("""a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each few for from
further had has have having he her here hers herself him himself his how i if in into is it its
itself just me more most my myself no nor not now of off on once only or other our ours ourselves
out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while
who whom why will with would you your yours yourself yourselves one two may many became first
known used however since often""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    """A deliberately light stemmer: plural/possessive endings only."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class InvertedIndex:
    """word -> {doc: term frequency}; also document lengths for BM25."""

    def __init__(self, docs: list[str], titles: list[str] | None = None):
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_len = np.zeros(len(docs))
        self.title_tokens = [set(tokenize(t)) for t in (titles or [""] * len(docs))]
        for d, text in enumerate(docs):
            counts = Counter(tokenize(text))
            self.doc_len[d] = sum(counts.values())
            for w, c in counts.items():
                self.postings[w][d] = c
        self.N = len(docs)
        self.avgdl = float(self.doc_len.mean())

    def df(self, w: str) -> int:
        return len(self.postings.get(w, ()))

    def idf(self, w: str) -> float:
        n = self.df(w)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def matching(self, query: str) -> set[int]:
        """Pages that contain at least one query word (the 'matches' of the brief)."""
        out = set()
        for w in set(tokenize(query)):
            out |= set(self.postings.get(w, ()))
        return out

    def bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for w in tokenize(query):
            idf = self.idf(w)
            for d, tf in self.postings.get(w, {}).items():
                norm = tf + k1 * (1 - b + b * self.doc_len[d] / self.avgdl)
                scores[d] += idf * tf * (k1 + 1) / norm
        return dict(scores)

    def tfidf_cosine(self, query: str) -> dict[int, float]:
        """Classic TF-IDF (log tf, idf = log N/df) with cosine normalisation of the page vector."""
        if not hasattr(self, "_norms"):
            sq = np.zeros(self.N)
            for w, post in self.postings.items():
                idf = math.log(self.N / len(post))
                for d, tf in post.items():
                    sq[d] += ((1 + math.log(tf)) * idf) ** 2
            self._norms = np.sqrt(sq) + 1e-12
        scores: dict[int, float] = defaultdict(float)
        for w in set(tokenize(query)):
            post = self.postings.get(w)
            if not post:
                continue
            idf = math.log(self.N / len(post))
            for d, tf in post.items():
                scores[d] += (1 + math.log(tf)) * idf * idf / self._norms[d]
        return dict(scores)

# ----------------------------------------------------------------------------
# Link analysis
# ----------------------------------------------------------------------------

def pagerank(A: sp.csr_matrix, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 1000):
    """Random surfer: follow a random out-link with probability alpha, otherwise jump to a
    uniformly random page. Pages with no out-links jump uniformly (the standard fix).
    Returns (scores summing to 1, iterations used)."""
    n = A.shape[0]
    out = np.asarray(A.sum(axis=1)).ravel()
    dangling = out == 0
    inv = np.where(dangling, 0, 1 / np.maximum(out, 1))
    P = sp.diags(inv) @ A                      # row-stochastic except dangling rows
    PT = P.T.tocsr()
    r = np.full(n, 1 / n)
    for it in range(1, max_iter + 1):
        new = alpha * (PT @ r + r[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(new - r).sum() < tol:
            return new, it
        r = new
    return r, max_iter


def hits(A: sp.csr_matrix, tol: float = 1e-10, max_iter: int = 1000):
    """Kleinberg's HITS: authority = sum of hubs pointing in, hub = sum of authorities
    pointed to; normalised each step. Returns (hub, authority), each summing to 1."""
    n = A.shape[0]
    AT = A.T.tocsr()
    h = np.full(n, 1 / n)
    a = h
    for _ in range(max_iter):
        a_new = AT @ h
        a_new /= a_new.sum() or 1
        h_new = A @ a_new
        h_new /= h_new.sum() or 1
        if np.abs(a_new - a).sum() + np.abs(h_new - h).sum() < tol:
            return h_new, a_new
        h, a = h_new, a_new
    return h, a


def add_link_farm(col: Collection, target: int, k: int, back_links: bool = True):
    """k new pages, each linking only to `target` (and, if back_links, target links back to
    each: the 'optimal' single-target farm of Gyongyi & Garcia-Molina). Returns (A, n_total).
    Farm pages get no text, so they never appear in results themselves."""
    n = col.n + k
    extra = [(col.n + j, target) for j in range(k)]
    if back_links:
        extra += [(target, col.n + j) for j in range(k)]
    return col.adjacency(n, extra), n

# ----------------------------------------------------------------------------
# Combined ranking
# ----------------------------------------------------------------------------

def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-15 else (x - lo) / (hi - lo)


class Engine:
    """search(query, method) returns [(doc, score), ...] best first.

    Methods
      'bm25'        text only
      'tfidf'       text only, TF-IDF cosine
      'pagerank'    combined: (1-w) * BM25' + w * logPR'      (default w = 0.3)
      'hits'        combined: (1-w) * BM25' + w * logAuth'
      'indegree'    combined: (1-w) * BM25' + w * log(1+indeg)'
      'human'       combined: (1-w) * BM25' + w * log(1+visits)'   (Wikispeedia player traffic)
    where x' is min-max scaled over the candidate set: the top `pool` pages by BM25.
    The log matters: PageRank is heavy-tailed, so without it a few hub pages (countries,
    'United States') would beat any text match. Re-ranking only the BM25 pool keeps the
    link prior from pulling in pages that do not match the query at all.
    """

    def __init__(self, col: Collection, alpha: float = 0.85, w: float = 0.3, pool: int = 100,
                 visits: np.ndarray | None = None):
        self.col, self.w, self.pool = col, w, pool
        self.index = InvertedIndex(col.texts, col.titles)
        self.A = col.adjacency()
        self.indeg = np.asarray(self.A.sum(axis=0)).ravel()
        self.set_graph(self.A, alpha)
        self.visits = visits

    def set_graph(self, A: sp.csr_matrix, alpha: float = 0.85):
        """Recompute link scores (used for alpha sweeps and link farms)."""
        self.alpha = alpha
        self.pr, _ = pagerank(A, alpha)
        self.hub, self.auth = hits(A)
        self.indeg_cur = np.asarray(A.sum(axis=0)).ravel()

    def prior(self, method: str) -> np.ndarray:
        n = self.col.n
        if method == "pagerank":
            return np.log(self.pr[:n])
        if method == "hits":
            return np.log(self.auth[:n] + 1e-12)
        if method == "indegree":
            return np.log1p(self.indeg_cur[:n])
        if method == "human":
            return np.log1p(self.visits)
        raise ValueError(method)

    def search(self, query: str, method: str = "pagerank", k: int = 10, w: float | None = None):
        w = self.w if w is None else w
        if method == "tfidf":
            s = self.index.tfidf_cosine(query)
            return sorted(s.items(), key=lambda x: -x[1])[:k]
        text = self.index.bm25(query)
        if not text:
            return []
        cand = sorted(text, key=lambda d: -text[d])[: self.pool]
        if method == "bm25":
            return [(d, text[d]) for d in cand[:k]]
        t = _minmax(np.array([text[d] for d in cand]))
        p = _minmax(self.prior(method)[cand])
        score = (1 - w) * t + w * p
        order = np.argsort(-score, kind="stable")[:k]
        return [(cand[i], float(score[i])) for i in order]

    def rank_of(self, query: str, doc: int, method: str) -> int | None:
        """1-based rank of doc for the query (None if it is not in the candidate pool)."""
        res = self.search(query, method, k=self.pool)
        for r, (d, _) in enumerate(res, 1):
            if d == doc:
                return r
        return None

# ----------------------------------------------------------------------------
# Extensions (our own additions beyond the brief's list)
# ----------------------------------------------------------------------------

def personalized_pagerank(A: sp.csr_matrix, teleport: np.ndarray, alpha: float = 0.85,
                          tol: float = 1e-10, max_iter: int = 1000) -> np.ndarray:
    """PageRank whose random jumps land only on a 'trusted' set (TrustRank-style).
    `teleport` is a non-negative vector; it is normalised to sum to 1.
    A page nobody trusted links to - like a freshly created farm page - gets no
    jump mass, so it has nothing of its own to pass on."""
    n = A.shape[0]
    v = teleport / teleport.sum()
    out = np.asarray(A.sum(axis=1)).ravel()
    dangling = out == 0
    PT = (sp.diags(np.where(dangling, 0, 1 / np.maximum(out, 1))) @ A).T.tocsr()
    r = v.copy()
    for _ in range(max_iter):
        new = alpha * (PT @ r + r[dangling].sum() * v) + (1 - alpha) * v
        if np.abs(new - r).sum() < tol:
            return new
        r = new
    return r


def adaptive_weight(n_matching: int, n_docs: int, w_max: float = 0.5) -> float:
    """How much to trust links for this query. A query that matches few pages is
    specific, so text already pins down the answer: use little link weight. A query that
    matches a large share of the collection is broad: text cannot choose, so lean on links.
    w = w_max * log(1+matches) / log(1+N)."""
    return w_max * math.log1p(n_matching) / math.log1p(n_docs)
