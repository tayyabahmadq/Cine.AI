#!/usr/bin/env python3
"""
CineAI command line — the Python version of the movie curator.

Run from version1-cloudflare/:

    python cli.py recommend "Interstellar"            # story + genre matches
    python cli.py recommend "Interstellar" --mood Dark --limit 5
    python cli.py mood Mind-Bending                   # mood board
    python cli.py about "Severance"                   # story brief
    python cli.py chat "Movies like Inception"        # one-shot curator answer
    python cli.py chat                                 # interactive curator
    python cli.py together "Dune" "The Office"        # watch-together compromise
    python cli.py list --genre Sci-Fi --type series   # browse catalog
    python cli.py stats                                # catalog stats
    python cli.py serve --port 8080                   # local web server + UI

Pure stdlib - works on any Python 3.10+.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cineai import chat  # noqa: E402
from cineai.engine import Engine, MOODS  # noqa: E402

try:
    from catalog_data import MOVIES  # bundled copy (also used by the Worker)
except ImportError:  # fall back to the main repo catalog when run from repo root
    repo_catalog = Path(__file__).resolve().parent.parent / "data" / "movies.json"
    import json

    MOVIES = json.loads(repo_catalog.read_text(encoding="utf-8"))

BOLD, GOLD, RED, PURPLE, DIM, RESET = "\033[1m", "\033[93m", "\033[91m", "\033[95m", "\033[2m", "\033[0m"


def _print_movie(m: dict, pct: int | None = None, reasons: list[str] | None = None) -> None:
    tag = f" {GOLD}{pct}% match{RESET}" if pct else ""
    print(f"  {BOLD}{m['title']}{RESET} ({m['year']}) · {', '.join(m['genres'])} · {m['rating']:.1f}/10{tag}")
    if reasons:
        print(f"    {DIM}↳ {'; '.join(reasons)}{RESET}")


def cmd_recommend(engine: Engine, args) -> None:
    seed = engine.get(args.title)
    if not seed:
        close = [m["title"] for m in engine.retrieve(args.title, 5)]
        sys.exit(f"Title not found: {args.title!r}\nDid you mean: {', '.join(close)}?")
    print(f"\n{BOLD}Because you liked {seed['title']}{RESET} ({', '.join(seed['genres'])}):\n")
    for r in engine.recommend_by_movie(seed, limit=args.limit, mood=args.mood):
        _print_movie(r["movie"], r["matchPct"], r["reasons"])
    print()


def cmd_mood(engine: Engine, args) -> None:
    mood = args.mood.title()
    if mood not in MOODS:
        sys.exit(f"Unknown mood {args.mood!r}. Choose from: {', '.join(MOODS)}")
    print(f"\n{BOLD}For a {mood.lower()} night:{RESET}\n")
    for p in engine.mood_rank(mood, limit=args.limit):
        _print_movie(p["movie"], p["matchPct"])
    print()


def cmd_about(engine: Engine, args) -> None:
    m = engine.get(args.title)
    if not m:
        sys.exit(f"Title not found: {args.title!r}")
    print(f"\n{BOLD}{m['title']}{RESET} ({m['year']}) · {m['type']} · {', '.join(m['genres'])}")
    print(f"{DIM}dir. {m['director']} · {', '.join(m['cast'])} · {m['runtime']}min · {m['rating']:.1f}/10{RESET}")
    print(f"Mood: {', '.join(m['mood'])}\n")
    print(m["plot"], "\n")


def cmd_chat(engine: Engine, args) -> None:
    if args.message:
        print(f"\n{PURPLE}CineAI:{RESET} {chat.answer(engine, args.message)}\n")
        return
    print(f"{BOLD}CineAI curator{RESET} {DIM}(interactive - 'quit' to exit){RESET}")
    while True:
        try:
            q = input(f"\n{GOLD}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"quit", "exit", "bye"}:
            break
        print(f"{PURPLE}cineai ›{RESET} {chat.answer(engine, q)}")


def cmd_together(engine: Engine, args) -> None:
    picks = []
    for t in args.titles:
        m = engine.get(t)
        if not m:
            sys.exit(f"Title not found: {t!r}")
        picks.append(m)
    half = max(1, len(picks) // 2)
    set_a, set_b = picks[:half], picks[half:] or picks[:1]
    print(f"\n{BOLD}Watch Together{RESET} - profile A: {', '.join(m['title'] for m in set_a)}")
    print(f"{' ' * 15} profile B: {', '.join(m['title'] for m in set_b)}\n")
    for c in engine.compromise(set_a, set_b, args.limit):
        m = c["movie"]
        print(f"  {BOLD}{m['title']}{RESET} ({m['year']}) - you {c['pctA']}% / them {c['pctB']}%")
        if c["reasons"]:
            print(f"    {DIM}↳ {'; '.join(c['reasons'])}{RESET}")
    print()


def cmd_list(engine: Engine, args) -> None:
    movies = engine.movies
    if args.genre:
        movies = [m for m in movies if args.genre in m["genres"]]
    if args.type:
        movies = [m for m in movies if m["type"] == args.type]
    if args.q:
        ql = args.q.lower()
        movies = [m for m in movies if ql in m["title"].lower()]
    print(f"\n{BOLD}{len(movies)} titles{RESET}\n")
    for m in movies[: args.limit]:
        _print_movie(m)
    print()


def cmd_stats(engine: Engine, _args) -> None:
    s = engine.stats()
    print(f"\n{BOLD}CineAI catalog{RESET}")
    for k, v in s.items():
        print(f"  {k:<8} {', '.join(map(str, v)) if isinstance(v, list) else v}")
    print()


def cmd_serve(_engine: Engine, args) -> None:
    from server import run_server

    run_server(port=args.port, open_browser=not args.no_open)


def main() -> None:
    ap = argparse.ArgumentParser(prog="cineai", description="CineAI - story-first movie curator (Python)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("recommend", help="story + genre matches for a title you loved")
    p.add_argument("title")
    p.add_argument("--mood", default=None, help="also fit this mood")
    p.add_argument("--limit", type=int, default=6)
    p.set_defaults(fn=cmd_recommend)

    p = sub.add_parser("mood", help="mood board picks")
    p.add_argument("mood")
    p.add_argument("--limit", type=int, default=8)
    p.set_defaults(fn=cmd_mood)

    p = sub.add_parser("about", help="story brief for one title")
    p.add_argument("title")
    p.set_defaults(fn=cmd_about)

    p = sub.add_parser("chat", help="ask the curator (one-shot or interactive)")
    p.add_argument("message", nargs="*", default=None)
    p.set_defaults(fn=lambda e, a: cmd_chat(e, argparse.Namespace(message=" ".join(a.message) or None)))

    p = sub.add_parser("together", help="watch-together compromise between two tastes")
    p.add_argument("titles", nargs="+", help="2+ titles: first half = you, rest = them")
    p.add_argument("--limit", type=int, default=5)
    p.set_defaults(fn=cmd_together)

    p = sub.add_parser("list", help="browse the catalog")
    p.add_argument("--genre", default=None)
    p.add_argument("--type", choices=["movie", "series"], default=None)
    p.add_argument("--q", default=None)
    p.add_argument("--limit", type=int, default=100)
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("stats", help="catalog stats")
    p.set_defaults(fn=cmd_stats)

    p = sub.add_parser("serve", help="run the local web server + cinematic UI")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--no-open", action="store_true", help="don't auto-open the browser")
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args()
    engine = Engine(MOVIES)
    try:
        args.fn(engine, args)
    except BrokenPipeError:
        pass  # e.g. `python cli.py ... | head` closing the pipe early


if __name__ == "__main__":
    main()
