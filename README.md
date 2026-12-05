# A Small Search Engine

**AIM608 Networks and Semantics I — End-term Mini Project 2**

We build and evaluate a search engine over 4,604 Wikispeedia articles. The project compares text ranking (BM25 and TF-IDF) with link-based signals (PageRank, HITS, in-degree, and human visits), combines text and link scores, and tests synthetic link farms.

## Files

| File | Purpose |
|---|---|
| `search_engine.ipynb` | Walkthrough, experiments, results, figures, and conclusions |
| `searchengine.py` | Collection loader, inverted index, BM25/TF-IDF, PageRank, HITS, combined ranking, and link-farm utilities |
| `analysis.py` | P@10, Cohen's κ, simulated clicks, alpha sweeps, known-item search, and link-farm experiments |
| `warmup.py` | PageRank vs. in-degree analysis on web-Stanford |
| `app.py`, `demo.html` | Local search demo with text/link ranking choices and a link-farm control |
| `eval/judgements.csv` | 20 queries and 375 pooled query-page pairs; both judge columns are filled |
| `figures/` | Plots written by the notebook |
| `get_data.sh` | Downloads the SNAP datasets into `data/` |
| `demos/` | Interactive link-analysis demos for slides 12–19 (self-contained HTML, open offline in any browser) |
| `DEMO_LINKS.md` | Online link for each demo, one per slide |
| `slides/AIM608_Search_Engine_Talk.pptx` | The presentation (31 slides, demo links on slides 12–19) |

## Run

Python 3 with NumPy, SciPy, pandas, NetworkX, and Matplotlib is required.

```bash
./get_data.sh       # once, if the data/ directory is not populated
python3 app.py      # start the demo at http://localhost:8608
```

Open `search_engine.ipynb` in Jupyter and run all cells. A full fresh run takes a few minutes; the graph warm-up, link-farm, and known-item experiments account for much of the runtime.

**Demo:** Search `animal` and compare BM25 with BM25 + PageRank. Then open **Link farm**, search `bird`, set the target to `Blackbird`, and add five farm pages. In the notebook experiment, the target moves from about rank 30 to rank 9 under BM25 + PageRank. HITS and human-traffic rankings are much less affected in this small-farm example.

## Ranking

For combined ranking, the engine selects the top 100 BM25 candidates, min-max scales the text and link scores, and uses:

**score = (1 − w) · BM25′ + w · link′**, with **w = 0.3** by default.

The link prior is transformed before scaling (log for PageRank/HITS; log1p for in-degree/human visits). This lets the prior reorder matching candidates but cannot add a page outside the BM25 candidate pool. BM25 and TF-IDF are also available as text-only baselines.

## Evaluation and results

The judgment file contains 375 pooled query-page pairs for 20 queries. Both judge columns are complete (375/375 each); raw agreement is **82.7%** and Cohen's **κ = 0.612**. Completeness can be checked from the CSV, but independent judging is a team process and cannot be verified from the file.

### Precision@10 by judge

| Ranking | Judge A | Judge B |
|---|---:|---:|
| BM25 | 0.730 | 0.860 |
| TF-IDF | 0.575 | 0.710 |
| BM25 + in-degree | 0.720 | 0.855 |
| BM25 + PageRank | 0.740 | 0.855 |
| BM25 + HITS | 0.720 | 0.840 |
| BM25 + human visits | 0.740 | 0.850 |

PageRank does not consistently improve P@10 across the two judges. In the simulated click model, BM25 + PageRank reduces the mean rank of the first relevant click compared with BM25: **1.613 → 1.219** for Judge A and **1.344 → 1.266** for Judge B. Click success increases from **0.934 → 0.954** and **0.953 → 0.961**, respectively.

### Additional experiments

| Experiment | Result |
|---|---|
| PageRank vs. in-degree | Spearman ρ = **0.966** on Wikispeedia and **0.589** on web-Stanford |
| Human visits vs. PageRank | Spearman ρ = **0.869**; players favor some subject gateways over structurally popular pages |
| Known-item title search | MRR@100: BM25 **0.964**, TF-IDF **0.787**, BM25 + in-degree **0.908**, BM25 + PageRank **0.899**, BM25 + HITS **0.941**, BM25 + human visits **0.893** |
| Link farms, 20 targets and up to 500 fake pages | BM25 + PageRank reached the top 10 for **10/20** targets (median 35 pages); BM25 + in-degree **6/20** (75 pages); BM25 + TrustRank **2/20** (200 pages); BM25, BM25 + HITS, and BM25 + human visits reached the top 10 for none |
| Large HITS farm stress test | For one synthetic target, its global HITS authority rank reached #1 with 9,500 farm pages; the estimated graph threshold was σ₁² ≈ **8,987** |

The query-adaptive weight was not a clear win: it lowered judged P@10 relative to fixed `w = 0.3` and produced 23 unjudged results. Its click-model metrics improved, so interpret those comparisons cautiously.

## Findings and limitations

- Text ranking can prefer pages that mention query terms over the intended overview.
- Link signals can improve simulated discovery speed, but do not consistently improve judged P@10.
- Query-breadth-based adaptive weighting did not improve judged precision in this evaluation.
- The farm results describe the tested synthetic attack and this curated graph; they do not establish that any method is universally resistant to manipulation.
- The collection is a small, clean 2007 Wikispeedia selection, not the open web.
- Relevance judgments are subjective and based on 20 queries and two judges. The click model is simulated with assumed parameters, not a real user study. The known-item test uses article titles of one or two tokens, not natural user queries.
- Unjudged results in the adaptive-weight evaluation are counted as non-relevant and are reported separately.

## Interactive demos (slides 12–19)

All eight demos are in `demos/` and online at https://arnav17032006-rgb.github.io/pagerank-demos/ (no sign-in needed). `DEMO_LINKS.md` lists the link for each slide.

## GenAI use

ChatGPT and Claude were used only to help generate the code files.

## Data and references

Wikispeedia: West & Leskovec (2012), *Human wayfinding in information networks*; West, Pineau & Precup (2009), IJCAI. Downloaded from SNAP. web-Stanford: Leskovec et al. (2009), SNAP.

Brin & Page (1998) · Kleinberg (1999) · Gyöngyi & Garcia-Molina (2005), *Link spam alliances* · Gyöngyi, Garcia-Molina & Pedersen (2004), *TrustRank* · Lempel & Moran (2000), *SALSA / TKC effect* · Robertson & Zaragoza (2009), *BM25* · Chuklin, Markov & de Rijke (2015), *Click Models for Web Search* · Easley & Kleinberg, *Networks, Crowds, and Markets*, ch. 14.
