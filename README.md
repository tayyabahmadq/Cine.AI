# CineAI — Version 1: Python + Cloudflare

Story-first movie recommendations in **pure Python** (stdlib only, zero
dependencies) — as a CLI, a local web server, and a deployable
**Cloudflare Worker**. Same dark cinematic UI and the same recommendation
brain as the local-LLM edition.

> Looking for the fine-tuned 0.5B/1.5B LLM edition (Next.js)? That is
> **Version 2** in the other package (`cineai-local-llm.zip`).

## What's inside

```
version1-cloudflare/
├── worker.py            Cloudflare Python Worker (entry point)
├── wrangler.toml        Cloudflare deploy config (python_workers flag)
├── catalog_data.py      100-title catalog as a Python module (generated)
├── ui_data.py           The UI HTML, bundled for the Worker (generated)
├── cineai/
│   ├── engine.py        TF-IDF story similarity + genre/mood engine
│   └── chat.py          Rule-based AI curator (grounded in the catalog)
├── cli.py               Command line interface
├── server.py            Local web server (stdlib http.server) + UI
└── static/index.html    Cinematic dark UI (single file)
```

## Quick start — CLI (no install)

Requires Python 3.10+.

```bash
python cli.py recommend "Interstellar"          # story + genre matches
python cli.py recommend "The Dark Knight" --limit 5
python cli.py mood Mind-Bending                 # mood board
python cli.py about "Severance"                 # story brief
python cli.py chat "Movies like Inception"      # one-shot curator
python cli.py chat                              # interactive chat
python cli.py together "Dune" "The Office"      # watch-together picks
python cli.py list --genre Sci-Fi --type series
python cli.py stats
```

## Quick start — local web server

```bash
python server.py                # opens http://localhost:8080
python server.py --port 9000 --no-open
```

Serves the cinematic UI + the same JSON API as the Worker:

| Endpoint | Description |
| --- | --- |
| `GET /api/health` | engine status + catalog stats |
| `GET /api/movies` | catalog (`?genre=`, `?type=`, `?mood=`, `?q=`) |
| `POST /api/recommend` | `{"title": "Inception"}` or `{"mood": "Dark"}` or `{"friendIds": [...]}` |
| `POST /api/chat` | `{"message": "..."}` → grounded curator answer |

## Deploy to Cloudflare (Python Workers)

Cloudflare Workers support Python natively (Pyodide runtime) — your engine
runs at the edge, no container, no server.

```bash
npm install -g wrangler     # once
cd version1-cloudflare
npx wrangler dev worker.py  # local edge preview at localhost:8787
npx wrangler deploy         # live in seconds on *.workers.dev
```

Requires `wrangler` v4+ and a free Cloudflare account (`wrangler login`).
The `python_workers` compatibility flag is already set in `wrangler.toml`.

## How recommendations work

1. **Story similarity** — TF-IDF vectors over each title's plot + themes +
   tone (title weighted x2), compared with cosine similarity. "Interstellar"
   surfaces *Arrival*, *Contact*-style premises — movies with similar story
   DNA, not just similar labels.
2. **Genre similarity** — Jaccard overlap + a primary-genre bonus.
3. **Mood fit** — Dark / Mind-Bending / Emotional / …
4. **Blend** — weighted mix, presented as a match % with human-readable
   reasons ("shares Sci-Fi + Drama DNA", `both explore "time dilation"`).

The chat module answers plot/metadata/similar/mood questions from the same
engine — completely offline, no API keys.

## Regenerating the bundled data

`catalog_data.py` and `ui_data.py` are generated from the shared catalog:

```bash
python tools/gen_bundles.py    # from the repo root (data/movies.json + static/index.html)
```

## Notes

- Python Workers is a Cloudflare beta; if your account lacks access, run the
  identical stack with `python server.py` on any host (Fly.io, Render, a VPS,
  a Raspberry Pi…) — it is dependency-free.
- The catalog (100 titles with story briefs) is shared with Version 2 and the
  fine-tuning dataset.
