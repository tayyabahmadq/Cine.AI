"""CineAI rule-based curator chat — grounded in the catalog, zero dependencies.

Handles the classic movie questions offline (no LLM needed): plots, similar
titles, moods, directors, cast, ratings, runtimes, and watch-together picks.
This is the same brain behind the Cloudflare Worker's /api/chat and the CLI's
`chat` command.
"""
from __future__ import annotations

import re

from .engine import Engine, MOODS, tokenize

MOOD_WORDS = {m.lower(): m for m in MOODS}


def _find_title(engine: Engine, q: str) -> dict | None:
    """Longest catalog title mentioned in the question (best match wins)."""
    best = None
    ql = f" {q.lower()} "
    for m in engine.movies:
        title = m["title"].lower()
        if f" {title} " in ql or f" {title}," in ql or f" {title}?" in ql or f" {title}'" in ql:
            if best is None or len(title) > len(best["title"]):
                best = m
    if best:
        return best
    # relaxed: significant title word overlap
    for m in engine.movies:
        words = [w for w in re.split(r"[^a-z0-9]+", m["title"].lower()) if len(w) > 3]
        if words and sum(1 for w in words if f" {w} " in ql) >= max(1, len(words) - 1) and len(words) > 1:
            return m
    return None


def _fmt_rec_list(recs: list[dict]) -> str:
    lines = []
    for i, r in enumerate(recs, 1):
        m = r["movie"]
        reason = r["reasons"][0] if r.get("reasons") else ""
        lines.append(f"{i}. {m['title']} ({m['year']}) - {r['matchPct']}% match" + (f", {reason}" if reason else ""))
    return "\n".join(lines)


def answer(engine: Engine, question: str) -> str:
    q = question.strip()
    ql = q.lower()

    title = _find_title(engine, q)
    mood = next((MOOD_WORDS[w] for w in MOOD_WORDS if re.search(rf"\b{w}\b", ql)), None)
    wants_similar = bool(re.search(r"\b(similar|like|alike|next|follow|more)\b", ql))
    wants_about = bool(re.search(r"\b(what|about|story|plot|happen|summary|premise)\b", ql))
    wants_best = bool(re.search(r"\b(best|top|great|good|recommend|suggest|pick)\b", ql)) and not title

    # A bare mood word ("dark", "chill") inside a watch request is a MOOD ask,
    # even though e.g. the series "Dark" exists — "something for a dark night".
    mood_request = mood and re.search(
        r"\b(something|anything|movie|movies|series|show|watch|tonight|night|weekend|friday|mood|vibe|feel)\b", ql
    ) and (title is None or title["title"].lower() == mood.lower() or not wants_about)
    if mood_request:
        title = None


    # ---- specific title + similar
    if title and wants_similar:
        recs = engine.recommend_by_movie(title, limit=4)
        return (
            f"If you loved {title['title']} ({', '.join(title['genres'])}), queue these next:\n\n"
            + _fmt_rec_list(recs)
        )

    # ---- specific title + metadata questions
    if title:
        if re.search(r"\b(director|directed|made|created|who made)\b", ql):
            return (
                f"{title['title']} ({title['year']}) was directed by {title['director']}, "
                f"starring {', '.join(title['cast'])}."
            )
        if re.search(r"\b(cast|star|actor|actors|starring)\b", ql):
            return f"{title['title']} stars {', '.join(title['cast'])}, directed by {title['director']}."
        if re.search(r"\b(long|length|runtime|minutes|duration)\b", ql):
            unit = "minutes per episode" if title["type"] == "series" else "minutes"
            return f"{title['title']} runs about {title['runtime']} {unit}."
        if re.search(r"\b(rating|rated|score|good is|imdb)\b", ql):
            return (
                f"{title['title']} is rated {title['rating']:.1f}/10 - a "
                f"{'series' if title['type'] == 'series' else 'movie'} blending "
                f"{', '.join(title['genres'])}. {title['plot']}"
            )
        if re.search(r"\b(genre|type|kind|category|mood|vibe)\b", ql):
            return (
                f"{title['title']} is {', '.join(title['genres'])} with "
                f"{', '.join(title['mood']).lower()} energy - {', '.join(title['tone'])}."
            )
        if re.search(r"\b(should i watch|worth|worth it|is it good)\b", ql):
            return (
                f"At {title['rating']:.1f}/10 with {', '.join(title['mood']).lower()} energy, "
                f"{title['title']} is a solid pick if {', '.join(title['genres']).lower()} works for you. "
                f"{title['plot']}"
            )
        # default for a bare title mention: the story brief
        return (
            f"{title['title']} ({title['year']}) - {', '.join(title['genres'])}, "
            f"{'series' if title['type'] == 'series' else 'movie'}, rated {title['rating']:.1f}/10.\n\n"
            + title["plot"]
        )

    # ---- mood requests
    if mood:
        picks = engine.mood_rank(mood, limit=4)
        lines = [f"For a {mood.lower()} night, I'd go with:"]
        for i, p in enumerate(picks, 1):
            m = p["movie"]
            lines.append(f"{i}. {m['title']} ({m['year']}) - {m['genres'][0]}, {m['rating']:.1f}/10, {p['matchPct']}% mood match")
        return "\n".join(lines)

    # ---- best-of by genre
    genre = next((g for g in engine.stats()["genres"] if g.lower() in ql), None)
    if wants_best and genre:
        top = [m for m in sorted(engine.movies, key=lambda x: -x["rating"]) if genre in m["genres"]][:4]
        lines = [f"The strongest {genre} titles in my catalog:"]
        for i, m in enumerate(top, 1):
            lines.append(f"{i}. {m['title']} ({m['year']}) - {m['rating']:.1f}/10, {', '.join(m['mood'][:2]).lower()} energy")
        return "\n".join(lines)

    # ---- general "what to watch"
    if re.search(r"\b(what|which|any).*(watch|stream|queue|tonight|weekend|friday)\b", ql) or wants_best:
        top = sorted(engine.movies, key=lambda x: -x["rating"])[:3]
        lines = ["Tonight I'd go with:"]
        for i, m in enumerate(top, 1):
            lines.append(f"{i}. {m['title']} ({m['year']}) - {m['rating']:.1f}/10, {', '.join(m['mood'][:2]).lower()} mood")
        lines.append("\nTell me a movie you loved and I'll find close story matches.")
        return "\n".join(lines)

    # ---- watch together
    if re.search(r"\b(together|friend|partner|both of us|couple)\b", ql):
        return (
            "Tell me two or three movies you each love - for example 'mix Interstellar and La La Land' - "
            "and I'll score every title for both tastes. In the web app, that's the Watch Together tab."
        )

    # ---- greetings / help / fallback
    if re.search(r"^\s*(hi|hello|hey|yo|sup|namaste)\b", ql):
        return (
            f"Hey! I'm CineAI, your movie curator. I know all {len(engine.movies)} titles in my catalog - "
            "ask me what a movie is about, what to watch after it, or what fits your mood tonight."
        )
    if re.search(r"\b(who are you|what are you|help|what can you)\b", ql):
        return (
            "I'm CineAI, a story-first movie curator. Try:\n"
            "- What is Severance about?\n"
            "- Movies like Interstellar\n"
            "- Something for a dark night\n"
            "- Best Sci-Fi titles\n"
            "- Mix Dune and The Office (watch together)"
        )

    # ---- last resort: retrieval-grounded suggestions
    hits = engine.retrieve(q, k=3)
    if hits and any(w in ql for w in tokenize(" ".join(h["title"] for h in hits))[:50]):
        return (
            "I think you're circling around these:\n\n"
            + "\n".join(f"- {m['title']} ({m['year']}) - {', '.join(m['genres'])}" for m in hits)
        )
    return (
        "I'm your AI curator - ask me anything about the "
        f"{len(engine.movies)} movies and series in my catalog:\n"
        "- 'What is Severance about?'\n"
        "- 'Something similar to Interstellar'\n"
        "- 'Best mind-bending series'\n"
        "- 'What should I watch on a Friday night?'"
    )
