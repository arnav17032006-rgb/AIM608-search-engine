"""Demo: a search box with results ranked by text alone and by text + links, side by side,
plus a link-farm control. Standard library only.

    python3 app.py            then open http://localhost:8608
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from searchengine import Engine, add_link_farm, human_visits, load_collection, personalized_pagerank

PORT = 8608
print("loading collection ...", flush=True)
COL = load_collection()
ENGINE = Engine(COL, visits=human_visits(COL))
LOCK = threading.Lock()
STATE = {"farm_target": None, "farm_size": 0, "back_links": True, "trust_pr": None}
PAGE = (Path(__file__).resolve().parent / "demo.html").read_text(encoding="utf-8")


def snippet(text, query, width=170):
    low, words = text.lower(), [w for w in query.lower().split() if len(w) > 2]
    pos = min([low.find(w) for w in words if low.find(w) >= 0] or [0])
    start = max(0, pos - 50)
    return ("… " if start else "") + text[start:start + width] + " …"


def results(query, method, w, k=10):
    if method == "trustrank":
        saved = ENGINE.pr
        ENGINE.pr = STATE["trust_pr"] if STATE["trust_pr"] is not None else saved
        res = ENGINE.search(query, "pagerank", k=k, w=w)
        ENGINE.pr = saved
    else:
        res = ENGINE.search(query, method, k=k, w=w)
    return [{"id": int(d), "title": COL.titles[d], "score": round(s, 4),
             "pagerank": float(ENGINE.pr[d]), "indegree": int(ENGINE.indeg_cur[d]),
             "snippet": snippet(COL.texts[d], query)} for d, s in res]


def set_farm(target_title, k, back_links):
    if not target_title or k <= 0:
        ENGINE.set_graph(ENGINE.A, ENGINE.alpha)
        STATE.update(farm_target=None, farm_size=0, trust_pr=None)
        return
    t = COL.titles.index(target_title)
    A, n = add_link_farm(COL, t, k, back_links)
    ENGINE.set_graph(A, ENGINE.alpha)
    STATE.update(farm_target=t, farm_size=k, back_links=back_links,
                 trust_pr=personalized_pagerank(A, np.r_[np.ones(COL.n), np.zeros(n - COL.n)], ENGINE.alpha))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json"):
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self._send(PAGE, "text/html")
        if u.path == "/titles":
            return self._send(json.dumps(COL.titles))
        with LOCK:
            if u.path == "/farm":
                set_farm(q.get("target"), int(q.get("k", 0)), q.get("back", "1") == "1")
                return self._send(json.dumps({"ok": True}))
            if u.path == "/search":
                query, method, w = q.get("q", ""), q.get("method", "pagerank"), float(q.get("w", 0.3))
                t = STATE["farm_target"]
                out = {"query": query, "matching": len(ENGINE.index.matching(query)),
                       "left": results(query, "bm25", w), "right": results(query, method, w),
                       "farm": {"target": COL.titles[t] if t is not None else None, "size": STATE["farm_size"]}}
                if t is not None:
                    out["farm"]["rank_text"] = ENGINE.rank_of(query, t, "bm25")
                    out["farm"]["rank_links"] = (ENGINE.rank_of(query, t, method) if method != "trustrank" else None)
                return self._send(json.dumps(out))
        self.send_error(404)


if __name__ == "__main__":
    print(f"ready: http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
