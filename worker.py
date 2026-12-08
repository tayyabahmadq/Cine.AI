"""
LEGACY v1 REFERENCE — not used by the deployed Cine AI site.
The live project is a static Cloudflare Pages site in public/; this Worker is
kept only to document the original edge-API edition. See README.md.

CineAI - Cloudflare Worker (Python).

Deploys the whole experience to the edge with Cloudflare's Python Workers:
the static cinematic UI, the story-similarity recommendation API and the
curator chat API - all in pure Python (Pyodide runtime), no server to manage.

Local dev:
    cd version1-cloudflare
    npx wrangler dev worker.py

Deploy:
    npx wrangler deploy

The Worker exposes:
    GET  /                 -> cinematic single-page UI
    GET  /api/health       -> engine status
    GET  /api/movies       -> full catalog (optional ?genre= &type= &mood= &q=)
    POST /api/recommend    -> {"title"|"movieId"?, "mood"?, "friendIds"?, "limit"?}
                              story+genre similarity, mood picks, or watch-together
    POST /api/chat         -> {"message": "..."} -> grounded curator answer
"""
from __future__ import annotations

import json
from urllib.parse import urlparse, parse_qs

from js import Headers, Response
from pyodide.ffi import create_proxy
from workers import set_bootstrap_factory

from catalog_data import MOVIES
from cineai import chat
from cineai.engine import Engine

# The engine builds its TF-IDF vectors once per isolate, then serves requests.
ENGINE = Engine(MOVIES)


def _json(payload, status: int = 200) -> Response:
    headers = Headers.new()
    headers.set("Content-Type", "application/json")
    headers.set("Cache-Control", "no-store")
    return Response.new(json.dumps(payload), {"status": status, "headers": headers})


def _html(body: str) -> Response:
    headers = Headers.new()
    headers.set("Content-Type", "text/html;charset=utf-8")
    return Response.new(body, {"headers": headers})


async def on_fetch(request, _env, _ctx):
    try:
        url = urlparse(request.url)
        path = url.path
        method = request.method.upper()
        qs = parse_qs(url.query)

        if path == "/" and method == "GET":
            from ui_data import UI_HTML

            return _html(UI_HTML)

        if path == "/api/health" and method == "GET":
            return _json({"ok": True, "engine": "python-worker", "catalog": ENGINE.stats()})

        if path == "/api/movies" and method == "GET":
            movies = ENGINE.movies
            genre = qs.get("genre", [None])[0]
            mood = qs.get("mood", [None])[0]
            typ = qs.get("type", [None])[0]
            q = qs.get("q", [None])[0]
            if genre:
                movies = [m for m in movies if genre in m["genres"]]
            if mood:
                movies = [m for m in movies if mood in m["mood"]]
            if typ in ("movie", "series"):
                movies = [m for m in movies if m["type"] == typ]
            if q:
                ql = q.lower()
                movies = [
                    m for m in movies
                    if ql in m["title"].lower()
                    or any(ql in g.lower() for g in m["genres"])
                    or any(ql in t.lower() for t in m["themes"])
                    or ql in m["director"].lower()
                    or any(ql in c.lower() for c in m["cast"])
                ]
            return _json({"movies": movies, "total": len(movies)})

        if path == "/api/recommend" and method == "POST":
            body = await request.json()
            data = body.to_py() if hasattr(body, "to_py") else dict(body)

            limit = max(1, min(12, int(data.get("limit", 8))))

            # Watch Together: compromise between two profiles
            friend_ids = data.get("friendIds") or []
            if friend_ids:
                friend = [ENGINE.by_id[i] for i in friend_ids if i in ENGINE.by_id][:3]
                mine = sorted(
                    (m for m in ENGINE.movies if m["rating"] >= 8.7),
                    key=lambda m: -m["rating"],
                )[:3]
                if not friend:
                    return _json({"error": "Pick at least one movie for the other person."}, 400)
                return _json({"mode": "watch-together", "compromise": ENGINE.compromise(mine, friend, 6)})

            seed = (
                ENGINE.by_id.get(data.get("movieId"))
                if data.get("movieId")
                else ENGINE.get(data.get("title", "")) if data.get("title")
                else None
            )
            if seed:
                recs = ENGINE.recommend_by_movie(seed, limit=limit, mood=data.get("mood"))
                return _json({"mode": "by-movie", "input": seed, "recommendations": recs})

            if data.get("mood"):
                picks = ENGINE.mood_rank(data["mood"], limit=limit)
                recs = [
                    {
                        "movie": p["movie"],
                        "matchPct": p["matchPct"],
                        "reasons": [
                            f"fits a {data['mood'].lower()} night",
                            "pure " + data["mood"].lower() + " energy"
                            if data["mood"] in p["movie"]["mood"]
                            else "light " + data["mood"].lower() + " touch",
                        ],
                    }
                    for p in picks
                ]
                return _json({"mode": "by-mood", "recommendations": recs})

            # top-rated picks for a cold profile
            top = sorted(ENGINE.movies, key=lambda m: -m["rating"])[:limit]
            recs = [
                {
                    "movie": m,
                    "matchPct": ENGINE._pct(0.35 * 0.55 + 0.2 * 0.4 + 0.35 * (m["rating"] / 10) + 0.075),
                    "reasons": [f'centres on "{m["themes"][0]}"', f"rated {m['rating']:.1f}/10"],
                }
                for m in top
            ]
            return _json({"mode": "for-you", "recommendations": recs})

        if path == "/api/chat" and method == "POST":
            body = await request.json()
            data = body.to_py() if hasattr(body, "to_py") else dict(body)
            message = str(data.get("message", "")).strip()
            if not message:
                return _json({"error": "message required"}, 400)
            return _json({"reply": chat.answer(ENGINE, message), "engine": "python-worker"})

        return _json({"error": "not found"}, 404)
    except Exception as e:  # noqa: BLE001 - edge runtime: never crash the isolate
        return _json({"error": f"worker error: {e}"}, 500)


def bootstrap():
    return {"fetch": create_proxy(on_fetch)}


set_bootstrap_factory(bootstrap)
