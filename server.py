#!/usr/bin/env python3
"""
CineAI local web server - zero dependencies (stdlib http.server).

Serves the same cinematic UI and API as the Cloudflare Worker, so you can run
the Python version locally:

    python server.py              # http://localhost:8080
    python server.py --port 9000  # custom port

Endpoints (identical to the Worker):
    GET  /                UI
    GET  /api/health      engine status
    GET  /api/movies      catalog (?genre= &type= &mood= &q=)
    POST /api/recommend   {"title"|"movieId"?, "mood"?, "friendIds"?, "limit"?}
    POST /api/chat        {"message": "..."}
"""
from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from cineai import chat
from cineai.engine import Engine

try:
    from catalog_data import MOVIES
except ImportError:
    repo_catalog = Path(__file__).resolve().parent.parent / "data" / "movies.json"
    MOVIES = json.loads(repo_catalog.read_text(encoding="utf-8"))

HERE = Path(__file__).resolve().parent
ENGINE = Engine(MOVIES)
UI_PATH = HERE / "static" / "index.html"


class Handler(BaseHTTPRequestHandler):
    server_version = "CineAI/1.0"

    # ------------------------------------------------------------------ helpers
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def log_message(self, fmt, *args):  # quieter logs
        print(f"[cineai] {self.command} {self.path}")

    # ------------------------------------------------------------------ routes
    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        qs = parse_qs(url.query)

        if url.path == "/":
            body = UI_PATH.read_bytes() if UI_PATH.exists() else b"<h1>CineAI</h1><p>static/index.html missing</p>"
            self._send(200, body, "text/html;charset=utf-8")
            return

        if url.path == "/api/health":
            self._json({"ok": True, "engine": "python-local", "catalog": ENGINE.stats()})
            return

        if url.path == "/api/movies":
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
            self._json({"movies": movies, "total": len(movies)})
            return

        self._json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        url = urlparse(self.path)
        data = self._body()

        if url.path == "/api/recommend":
            limit = max(1, min(12, int(data.get("limit", 8))))

            friend_ids = data.get("friendIds") or []
            if friend_ids:
                friend = [ENGINE.by_id[i] for i in friend_ids if i in ENGINE.by_id][:3]
                mine = sorted((m for m in ENGINE.movies if m["rating"] >= 8.7), key=lambda m: -m["rating"])[:3]
                if not friend:
                    self._json({"error": "Pick at least one movie for the other person."}, 400)
                    return
                self._json({"mode": "watch-together", "compromise": ENGINE.compromise(mine, friend, 6)})
                return

            seed = (
                ENGINE.by_id.get(data.get("movieId"))
                if data.get("movieId")
                else ENGINE.get(data.get("title", "")) if data.get("title")
                else None
            )
            if seed:
                recs = ENGINE.recommend_by_movie(seed, limit=limit, mood=data.get("mood"))
                self._json({"mode": "by-movie", "input": seed, "recommendations": recs})
                return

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
                self._json({"mode": "by-mood", "recommendations": recs})
                return

            top = sorted(ENGINE.movies, key=lambda m: -m["rating"])[:limit]
            recs = [
                {
                    "movie": m,
                    "matchPct": ENGINE._pct(0.35 * 0.55 + 0.2 * 0.4 + 0.35 * (m["rating"] / 10) + 0.075),
                    "reasons": [f'centres on "{m["themes"][0]}"', "rated " + format(m["rating"], ".1f") + "/10"],
                }
                for m in top
            ]
            self._json({"mode": "for-you", "recommendations": recs})
            return

        if url.path == "/api/chat":
            message = str(data.get("message", "")).strip()
            if not message:
                self._json({"error": "message required"}, 400)
                return
            self._json({"reply": chat.answer(ENGINE, message), "engine": "python-local"})
            return

        self._json({"error": "not found"}, 404)


def run_server(port: int = 8080, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"[cineai] Python local server · http://localhost:{port}")
    print(f"[cineai] {len(ENGINE.movies)} titles indexed · story-similarity engine ready")
    if open_browser:
        webbrowser.open(f"http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[cineai] bye")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CineAI local web server (stdlib only)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    run_server(port=args.port, open_browser=not args.no_open)
