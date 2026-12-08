<div align="center">

# 🎬 Cine AI

### **Watch what you love. Understand why.**

**A transparent, story-first movie recommender that shows its homework — built as a zero-backend static site for Cloudflare Pages.**

`166 titles` · `top-12 neighbours` · `latent taste vectors` · `rating distributions` · `no sign-up` · `no API keys`

</div>

---

## 📌 What this project is

**Cine AI** (formerly *CineMovie.IO*) sits between interactive movie discovery and transparent machine-learning intuition. Instead of hiding recommendations inside a black box, it exposes the actual numbers behind every match:

- **TF‑IDF story similarity** → cosine similarity over plot, themes, tone, genres and studio
- **Latent factors** → a regularized matrix-factorization model trained offline with SGD
- **Rating distributions** → per-title histograms you can inspect
- **Explainability** → every card carries a human-readable reason and three comparable scores

A query like **Toy Story** returns *Toy Story 2, Toy Story 4, Toy Story 3, Up, Monsters, Inc., Finding Dory, Ratatouille* and *A Bug's Life* — along with the cosine, latent and blended scores that produced that ranking.

> **Deployment model:** the entire experience is a **static site**. The Python code is an **offline training pipeline** that generates JSON + SVG artifacts; Cloudflare Pages only serves files. There is no server, no database, no account system, and nothing to sign up for.

---

## 🧭 Table of contents

| # | Section | What you'll find |
|---|---|---|
| 1 | [At a glance](#-at-a-glance) | Scope, stack, audience |
| 2 | [System architecture](#-system-architecture) | End-to-end Mermaid flow |
| 3 | [Data & model pipeline](#-data--model-pipeline) | Offline training workflow |
| 4 | [The maths](#-the-maths) | Formulas, RMSE, blending |
| 5 | [Runtime flow](#-runtime-flow) | What happens on a click |
| 6 | [Features & phases](#-features--phases) | Three-phase delivery map |
| 7 | [Folder structure](#-folder-structure) | Where everything lives |
| 8 | [Run it locally](#-run-it-locally) | Windows / macOS / Linux |
| 9 | [Deploy to Cloudflare Pages](#-deploy-to-cloudflare-pages) | CI/CD-ready steps |
| 10 | [Quality, risks & metrics](#-quality-risks--metrics) | Honest evaluation |
| 11 | [Extend the catalog](#-extend-the-catalog) | Add movies, swap in MovieLens |
| 12 | [Changelog](#-changelog) | v1 → v2 |

---

## ⚡ At a glance

| Dimension | Detail |
|---|---|
| **Product** | Interactive movie discovery with visible ML intuition |
| **Audience** | Movie fans, students learning collaborative filtering, product builders |
| **Frontend** | One HTML file + CSS + vanilla JS — no framework, no build step |
| **Backend** | **None.** Precomputed JSON lookup in the browser |
| **Training** | Python 3.10+, standard library only |
| **Hosting** | Cloudflare Pages (`public/` is the build output) |
| **Catalog** | 166 titles — 131 films, 35 series, 17 genres, 12 moods |
| **Posters** | 166 locally generated SVG posters — no external image host |
| **Privacy** | Likes and no-match queries live in `localStorage`; nothing is transmitted |

---

## 🏗 System architecture

The key design decision is the hard separation between **offline training** (heavy math, runs once) and **online serving** (pure file reads, runs on every visit).

```mermaid
flowchart LR
    subgraph OFFLINE["⚙️ OFFLINE · runs locally / in CI"]
        A["data/catalog.json<br/>166 enriched titles"] --> B["tools/build_catalog.py<br/>merge + normalize + studios"]
        B --> C["pipeline/build_artifacts.py"]
        C --> C1["TF‑IDF vectors<br/>cosine top‑K"]
        C --> C2["SGD matrix factorization<br/>latent qᵢ + RMSE"]
        C --> C3["Rating distributions<br/>1–10 buckets"]
        C --> C4["Procedural SVG posters"]
        C1 & C2 & C3 & C4 --> D["public/data/*.json<br/>public/assets/posters/*.svg"]
    end

    subgraph EDGE["☁️ CLOUDFLARE PAGES · static only"]
        D --> E[("CDN / edge cache")]
        E --> F["index.html · styles.css · app.js"]
    end

    subgraph BROWSER["💻 BROWSER · zero latency math"]
        F --> G["State store<br/>likes · mood · filters"]
        G --> H["Six workspaces<br/>Discover / Directory / Mood<br/>Taste / Lab / Curator"]
        H --> I["Similarity bars · histograms<br/>latent vectors · reasons"]
    end

    style OFFLINE fill:#07121b,stroke:#00e5ff,stroke-width:1px,color:#e9f8fc
    style EDGE fill:#07121b,stroke:#22d3ee,stroke-width:1px,color:#e9f8fc
    style BROWSER fill:#02060a,stroke:#3b9dff,stroke-width:1px,color:#e9f8fc
```

**Why this shape?**

- Latency: a recommendation is an array lookup — measured at **~2 ms** in-browser.
- Cost: static assets on a free edge plan; no compute per request.
- Reliability: no cold starts, no API rate limits, no broken empty states from a dead backend.
- Honesty: the "black box" is a JSON file with every component score exposed.

---

## 🔬 Data & model pipeline

```mermaid
flowchart TD
    S1["1 · Ingest<br/>100 original titles + 66 directory additions"] --> S2["2 · Normalize<br/>themes, tone, genres, cast, runtime"]
    S2 --> S3["3 · Enrich<br/>studio tags · deterministic rating counts"]

    S3 --> T1["TF‑IDF<br/>title ×2 + plot + themes ×2<br/>+ tone + genres + studio"]
    S3 --> T2["Seeded synthetic ratings<br/>260 users × 166 items<br/>user taste = 3 favourite genres"]

    T1 --> T3["L2-normalized item vectors<br/>vocab = 3,252"]
    T2 --> T4["85 / 15 train–test split<br/>22,084 train · 3,789 test"]

    T3 --> T5["Item–item cosine<br/>cos(u,v) = u·v / ‖u‖‖v‖"]
    T4 --> T6["Regularized SGD<br/>k=16 · η=0.008 · λ=0.06 · 40 epochs"]

    T6 --> T7["Centered item factors qᵢ<br/>+ held-out RMSE"]
    T5 --> T8["Blend<br/>0.48 story + 0.28 latent<br/>+ 0.10 genre + 0.08 studio + 0.06 quality"]
    T7 --> T8

    T8 --> T9["Top‑K = 12 neighbours<br/>+ human-readable reasons"]
    S3 --> T10["Per-title rating histogram<br/>10 buckets, seeded"]
    S3 --> T11["SVG poster per title"]

    T9 --> O["public/data/<br/>movies.json · similarity.json · model.json"]
    T10 --> O
    T11 --> P["public/assets/posters/"]
    T7 --> R["public/data/model.json<br/>RMSE report"]

    style T8 fill:#052732,stroke:#00e5ff,stroke-width:2px,color:#e9f8fc
    style O fill:#07121b,stroke:#22d3ee,color:#e9f8fc
```

> **On the rating data:** MovieLens is not bundled with this repository. The pipeline therefore builds a *seeded, reproducible* user–item matrix from each title's aggregate score and simulated genre preferences. It exercises the full MF machinery honestly (real SGD, real held-out RMSE). To train on real data, replace `build_ratings()` in `pipeline/build_artifacts.py` with a MovieLens CSV loader — the frontend needs no changes.

---

## 🧮 The maths

### 1 · Content similarity (baseline)

$$
\text{tf-idf}(w,d)=\text{tf}(w,d)\cdot\left(\log\frac{N+1}{\text{df}(w)+1}+1\right),
\qquad
\cos(u,v)=\frac{u\cdot v}{\lVert u\rVert\,\lVert v\rVert}
$$

TF‑IDF vectors are L2-normalized, so the dot product *is* cosine similarity. Title terms are double-weighted; themes are double-weighted; studio tags give franchise cousins (Pixar ↔ Pixar) a legitimate lift.

### 2 · Collaborative filtering (latent factors)

$$
\hat r_{ui}=\mu+b_u+b_i+p_u^{\top}q_i
\qquad
\text{RMSE}=\sqrt{\frac{1}{N}\sum_{u,i}(r_{ui}-\hat r_{ui})^2}
$$

SGD updates, with learning rate η and regularization λ:

$$
e_{ui}=r_{ui}-\hat r_{ui},\quad
b \mathrel{+}= \eta(e-\lambda b),\quad
p_u \mathrel{+}= \eta(e\,q_i-\lambda p_u),\quad
q_i \mathrel{+}= \eta(e\,p_u^{\text{old}}-\lambda q_i)
$$

### 3 · Measured result

| Metric | Value | Meaning |
|---|---:|---|
| Factorization | `k = 16` | latent taste dimensions |
| Regularization | `λ = 0.06` | controls overfitting |
| Learning rate | `η = 0.008` | SGD step size |
| Epochs | `40` | full passes over training rows |
| Train RMSE | `0.5920` | fit on 22,084 observed ratings |
| **Test RMSE** | **`0.6886`** | held-out 3,789 ratings |
| Bias-only baseline | `0.8274` | model without latent interaction |
| **Improvement** | **`16.8 %`** | latent factors genuinely help |

### 4 · Blend & cold-start damping

```
blend = 0.48·story + 0.28·latent + 0.10·genre + 0.08·studio + 0.06·quality
latent *= 0.45 + 0.55·(n / (n + 400))       # shrinkage for low-volume titles
match% = clamp(50 + 49·blend, 41, 99)
```

The shrinkage term is the cold-start mitigation: a title with few ratings is pulled toward neutral rather than producing a wild similarity score.

---

## 🔄 Runtime flow

```mermaid
sequenceDiagram
    actor U as Visitor
    participant P as Cloudflare Pages (CDN)
    participant J as app.js (browser)
    participant D as JSON artifacts

    U->>P: GET /cine-ai
    P-->>J: index.html + css + js
    J->>D: fetch movies.json / similarity.json / model.json
    D-->>J: 166 titles · 166 top-K lists · metrics
    J->>J: populate selects, restore likes from localStorage

    U->>J: type "Toy Story"
    J->>J: typeahead (normalized substring match)
    U->>J: Enter / click
    J->>J: resolve title → similarity["toy-story"]
    J-->>U: hero + 12 cards with cosine / latent / blend bars
    J-->>U: latency readout ("~2 ms lookup · read-only")

    U->>J: open Under the Hood
    J-->>U: formulas · RMSE · comparison table · histogram · latent vector
    U->>J: add to My Taste
    J->>J: save to localStorage (never leaves device)
```

### Workspace map

```mermaid
flowchart TD
    A[Discover] -->|query title| B[Nearest neighbours]
    B -->|inspect| C[Under the Hood]
    B -->|+ add| D[My Taste]
    D -->|blend seeds| E[Personalized ranking]
    D -->|two seeds| F[Watch Together]
    A -->|browse all| G[Directory]
    A -->|browse by feeling| H[Mood Board]
    C -->|ask| I[Curator]
    I -->|grounded in catalog| B

    style A fill:#052732,stroke:#00e5ff,color:#e9f8fc
    style C fill:#052732,stroke:#00e5ff,color:#e9f8fc
```

---

## ✅ Features & phases

| Phase | Feature | Status | Where |
|---|---|:---:|---|
| **1 · MVP** | Repository, brand, black/cyan dark UI | ✅ | `public/styles.css` |
| | Rating ingestion + similarity computation | ✅ | `pipeline/build_artifacts.py` |
| | Top‑K neighbor artifacts + rating stats | ✅ | `public/data/similarity.json` |
| | Search + autocomplete + ranked cards | ✅ | Discover |
| | "How it works" formula/code view | ✅ | Under the Hood |
| **2 · Intuition** | Rating-distribution histogram | ✅ | Under the Hood |
| | Baseline cosine vs latent side-by-side | ✅ | Comparison table |
| | Mobile / desktop responsive layout | ✅ | CSS media queries |
| | Keyboard navigation + empty states | ✅ | Typeahead ↑↓/Enter/Esc, cards |
| **3 · Scale** | 166-title online directory | ✅ | Directory |
| | Liked/rated session state → blended taste | ✅ | My Taste (`localStorage`) |
| | Watch Together (two-seed compromise) | ✅ | My Taste |
| | Anonymous no-match query log | ✅ | Local-only `localStorage` |
| | SEO metadata + OpenGraph + sitemap | ✅ | `<head>`, `robots.txt`, `sitemap.xml` |
| | Latency readout on every query | ✅ | Discover (`performance.now()`) |
| | Posters for all titles | ✅ | 166 generated SVGs |

---

## 📁 Folder structure

```text
Cine.AI/
├── public/                          ← Cloudflare Pages build output
│   ├── index.html                   single-page UI + SEO / JSON-LD
│   ├── styles.css                   black + cyan design system
│   ├── app.js                       six workspaces, all client-side
│   ├── data/
│   │   ├── movies.json              catalog + posters + histograms + latent vectors
│   │   ├── similarity.json          top-12 neighbours with all component scores
│   │   └── model.json               RMSE, hyperparameters, vocab, genre counts
│   ├── assets/
│   │   ├── posters/*.svg            166 procedurally generated posters
│   │   ├── favicon.svg
│   │   └── og-image.svg             social share card
│   ├── _headers                     CDN cache + security headers
│   ├── robots.txt
│   └── sitemap.xml
├── data/
│   ├── catalog.json                 generated source of truth (166 titles)
│   └── new_titles.py                66 curated directory additions
├── .github/workflows/deploy.yml     verify + deploy to Cloudflare Pages
├── tools/
│   ├── build_catalog.py             merge + normalize + studio enrichment
│   └── verify_site.py               CI validation of JSON, posters, RMSE
├── pipeline/
│   └── build_artifacts.py           TF-IDF → cosine → SGD → RMSE → JSON/SVG
├── cineai/                          original Python engine (CLI/reference)
│   ├── engine.py                    TF-IDF story engine
│   └── chat.py                      rule-based curator
├── cli.py · server.py · worker.py   legacy v1 entry points (kept for reference)
├── wrangler.toml                    Pages config (output = public/)
└── README.md                        this document
```

---

## 💻 Run it locally

### Option A — just view the site

```powershell
cd Cine.AI\public
python -m http.server 8080
# open http://localhost:8080
```

> JSON is fetched with `fetch()`, so opening `index.html` via `file://` won't work — use any local HTTP server.

### Option B — regenerate everything

```powershell
cd Cine.AI
python tools/build_catalog.py        # data/catalog.json
python pipeline/build_artifacts.py   # public/data/* + 166 posters
```

Expected output:

```text
[1/6] TF-IDF over 166 documents ...
[3/6] SGD matrix factorization (k=16, 40 epochs) ...
       RMSE 0.6886 (bias-only baseline 0.8274)
Done. 166 posters, 166 top-K lists, 4,724,130 simulated ratings.
```

### Option C — legacy Python CLI (v1 reference)

```powershell
python cli.py recommend "Interstellar"
python cli.py mood Mind-Bending
python cli.py stats
```

---

## ☁️ Deploy & CI/CD

This is a **static site**: there is no build step, no Worker entry point and no server. `public/` is the deployment output and it is fully committed — that is the entire deployment.

### Option 1 — GitHub Actions (recommended)

`.github/workflows/deploy.yml` runs on every push to `main`:

1. **Verify job** — `python tools/verify_site.py` checks JSON validity, poster references, top‑K integrity and that the latent model beats the baseline; `node --check public/app.js` checks the frontend.
2. **Deploy job** — uploads `public/` with `wrangler pages deploy`.

Add two repository secrets (**Settings → Secrets and variables → Actions → New repository secret**):

| Secret | Where to get it |
|---|---|
| `CLOUDFLARE_API_TOKEN` | Cloudflare dashboard → **My Profile → API Tokens** → *Edit Cloudflare Workers* (or create a token with **Account:Cloudflare Pages:Edit**) |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare dashboard URL, or **Workers & Pages → Account ID** in the right sidebar |

Then push. If the secrets are absent, the verify job still runs and the deploy step prints a clear skip warning instead of failing.

### Option 2 — Deploy from your terminal

```powershell
npm install -g wrangler
npx wrangler login
npx wrangler pages deploy public --project-name cine-ai
```

### Option 3 — Cloudflare Git integration

If you connect this repo inside Cloudflare Pages, use **exactly** these settings:

| Setting | Value |
|---|---|
| Framework preset | **None** |
| Build command | **empty** |
| **Deploy command** | **empty** ⚠️ |
| Build output directory | `public` |
| Root directory | `/` |
| Environment variables | none |

> ⚠️ A deploy command of `npx wrangler deploy` causes **`Missing entry-point to Worker script or to assets directory`**. That command is for Workers, not Pages, and looks for `./dist`. Clear it, or disconnect the Git integration and use Option 1. Do not run both pipelines at once.

`wrangler.toml` declares `pages_build_output_dir = "public"`, so the folder is unambiguous. `public/_headers` sets caching and security headers on the CDN.

---

## 🛡 Quality, risks & metrics

### Risks & mitigations

| Risk | Mitigation implemented |
|---|---|
| Cold-start / niche titles | Rating-volume shrinkage on latent scores; genre+studio fallbacks; min match floor of 41 % |
| Partial / alternate titles | Normalized case-insensitive matching + live typeahead + token-overlap fallback |
| Noisy synthetic ratings | Fixed seed, held-out split, regularization, honest RMSE reporting |
| Broken external images | All posters are local SVG — zero third-party image requests |
| Privacy concerns | No accounts, no cookies, no analytics; likes/no-match queries stay in `localStorage` |
| Slow queries | Top‑K precomputed; measured in-browser lookup ≈ 2 ms |

### Success metrics tracked in-product

| Metric | How the UI surfaces it |
|---|---|
| **Performance** | `12 neighbours · ~2 ms lookup · read-only` badge under the query bar |
| **Engagement** | Cards are clickable → reseed; liked-titles count in My Taste |
| **Comprehension** | Formula cards, three-bar comparison, histogram, latent vector, explanations on every card |
| **Catalog coverage** | `166 titles indexed` + Directory counts + filter result counts |
| **Missing queries** | No-match strings stored locally and counted in My Taste for future catalog expansion |

---

## 🧩 Extend the catalog

1. Add an entry to `data/new_titles.py` using the existing schema:
   ```python
   {
       "id": "the-fifth-element", "title": "The Fifth Element", "year": 1997,
       "type": "movie", "genres": ["Sci-Fi", "Adventure", "Comedy"],
       "mood": ["Happy", "Epic", "Nostalgic"], "tone": ["zany", "colorful", "kinetic"],
       "themes": ["space opera", "rescue mission", "multilingual city", "chosen one", "love"],
       "plot": "...", "rating": 7.6, "runtime": 126,
       "director": "Luc Besson", "cast": ["Bruce Willis", "Milla Jovovich", "Gary Oldman"],
       "language": "English",
   }
   ```
2. Run `python tools/build_catalog.py`.
3. Run `python pipeline/build_artifacts.py`.
4. Commit `data/catalog.json`, `public/data/` and the new poster; push → Pages redeploys.

**To use real MovieLens ratings:** replace `build_ratings()` with a CSV reader returning `{"users", "ratings", "test", "genres"}`; every downstream stage (SGD, RMSE, top‑K, histograms) stays identical.

---

## 📜 Changelog

### v2 — **Cine AI** *(this release)*

- Renamed from **CineMovie.IO / CineAI v1** to **Cine AI**.
- Re-platformed from a Python Cloudflare **Worker** to a **static Cloudflare Pages** site.
- Brand theme changed from gold/red/purple to **black + cyan blue**.
- Catalog expanded 100 → **166** titles, including the Pixar cluster from the original product vision.
- Added **166 procedural SVG posters**, full metadata, rating distributions and latent vectors.
- Added six workspaces: Discover, Directory, Mood Board, My Taste, Under the Hood, Curator.
- Added top‑K artifact precomputation, cosine vs latent comparison, RMSE report, cold-start damping.
- Added SEO metadata, OpenGraph card, JSON-LD, `robots.txt`, `sitemap.xml`.

### v1 — CineMovie.IO

- Python stdlib TF‑IDF story engine, CLI, local server and Python Worker.
- 100-title catalog, mood board and rule-based curator.

---

<div align="center">

**Cine AI** — built as a college-scale project that treats explainability as a feature, not an afterthought.

[![Static site](https://img.shields.io/badge/static-Cloudflare%20Pages-00e5ff)](#-deploy-to-cloudflare-pages)
[![No sign-up](https://img.shields.io/badge/auth-none-22d3ee)](#-what-this-project-is)
[![Python pipeline](https://img.shields.io/badge/pipeline-stdlib-3b9dff)](#-data--model-pipeline)
[![License: educational use](https://img.shields.io/badge/use-educational-7c9aa7)](#-what-this-project-is)

</div>
