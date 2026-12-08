"""CineAI recommendation engine (pure stdlib).

The same story-first engine that powers the Next.js app, ported to Python so
the CLI, the local server and the Cloudflare Worker all share one brain:

- Story similarity : TF-IDF over plot + themes + tone (+ title x2), cosine
- Genre similarity : Jaccard overlap + primary-genre bonus
- Mood fit         : overlap with the input's moods or the user's taste
- Explainability   : every recommendation carries human-readable reasons
"""
from __future__ import annotations

import math
from typing import Iterable

STOP = set(
    """the a an and or of in on to at by for with from as is are was were be been it its
    this that these those his her their they them who whom which when where while after
    before into out up down over under about against between through during without within
    must find finds found come comes went gone make makes made take takes took get gets put
    puts keep keeps let lets one two all any both each few more most other some such only
    own same than too very just also now new old way but not can will has had have him she
    he you your how what why story film series movie man men woman women""".split()
)

MOODS = [
    "Dark", "Happy", "Chill", "Thriller", "Mind-Bending", "Emotional", "Romantic",
    "Epic", "Nostalgic", "Gritty", "Wholesome", "Mysterious",
]

GENRES = [
    "Sci-Fi", "Thriller", "Drama", "Action", "Horror", "Comedy", "Romance",
    "Animation", "Crime", "Mystery", "Fantasy", "Adventure", "War", "Biography",
]


def tokenize(text: str) -> list[str]:
    cleaned = "".join(c if c.isalnum() else " " for c in text.lower())
    return [w for w in cleaned.split() if len(w) >= 3 and w not in STOP]


def _doc_tokens(m: dict) -> list[str]:
    title = tokenize(m["title"])
    themes = [t for th in m["themes"] for t in tokenize(th)]
    return (
        title + title
        + tokenize(m["plot"])
        + themes + themes
        + tokenize(" ".join(m["tone"]))
        + tokenize(" ".join(m["genres"]))
    )


class Engine:
    def __init__(self, movies: list[dict]):
        self.movies = movies
        self.by_id = {m["id"]: m for m in movies}
        self.by_title = {m["title"].lower(): m for m in movies}

        df: dict[str, int] = {}
        tfs: dict[str, dict[str, float]] = {}
        for m in movies:
            toks = _doc_tokens(m)
            total = len(toks) or 1
            bag: dict[str, int] = {}
            for t in toks:
                bag[t] = bag.get(t, 0) + 1
            tfs[m["id"]] = {w: c / total for w, c in bag.items()}
            for w in bag:
                df[w] = df.get(w, 0) + 1
        n = len(movies)
        self.vec: dict[str, dict[str, float]] = {}
        for m in movies:
            vec = {w: t * (math.log((n + 1) / (df.get(w, 0) + 1)) + 1) for w, t in tfs[m["id"]].items()}
            norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
            self.vec[m["id"]] = {w: x / norm for w, x in vec.items()}

    # ------------------------------------------------------------------ helpers
    def get(self, id_or_title: str) -> dict | None:
        k = id_or_title.strip().lower()
        if k in self.by_id:
            return self.by_id[k]
        if k in self.by_title:
            return self.by_title[k]
        for m in self.movies:
            if k in m["title"].lower() and len(k) > 3:
                return m
        return None

    def plot_sim(self, a: str, b: str) -> float:
        va, vb = self.vec[a], self.vec[b]
        small, big = (va, vb) if len(va) < len(vb) else (vb, va)
        return sum(v * big.get(w, 0.0) for w, v in small.items())

    def genre_sim(self, a: dict, b: dict) -> float:
        inter = len(set(a["genres"]) & set(b["genres"]))
        union = len(set(a["genres"]) | set(b["genres"])) or 1
        bonus = 0.15 if a["genres"][0] == b["genres"][0] else 0.0
        return min(1.0, inter / union + bonus)

    @staticmethod
    def _pct(raw: float) -> int:
        return max(41, min(99, round(50 + raw * 52)))

    def _reasons(self, seed: dict | None, m: dict, ps: float, gs: float, mood: str | None, dna: list | None) -> list[str]:
        out: list[str] = []
        dna = dna or []
        if seed:
            shared = [g for g in seed["genres"] if g in m["genres"]]
            if shared:
                out.append("shares " + " + ".join(shared[:2]) + " DNA")
            shared_themes = [t for t in seed["themes"] if t in m["themes"]]
            if len(shared_themes) >= 2:
                out.append(f'explores "{shared_themes[0]}" and "{shared_themes[1]}" like {seed["title"]}')
            elif shared_themes:
                out.append(f'both explore "{shared_themes[0]}"')
            elif ps >= 0.8:
                out.append(f"{ps * 100:.0f}% story overlap with {seed['title']}")
            elif gs >= 0.65:
                out.append(f"close {seed['genres'][0]} cousin of {seed['title']}")
        elif dna:
            top = next((d for d in dna if d["genre"] in m["genres"]), None)
            if m["themes"]:
                out.append(f'centres on "{m["themes"][0]}"')
            if top:
                out.append(f"feeds your {top['genre']} streak ({top['pct']}% of your taste)")
            elif m["mood"]:
                out.append(f"pure {m['mood'][0].lower()} energy")
        if mood:
            out.append(f"fits a {mood.lower()} night")
        elif seed:
            hit = next((x for x in seed["mood"] if x in m["mood"]), None)
            if hit:
                out.append(f"matches its {hit.lower()} energy")
        if m["rating"] >= 8.4:
            out.append(f"highly rated ({m['rating']:.1f}/10)")
        elif m["rating"] >= 7.8:
            out.append(f"well rated ({m['rating']:.1f}/10)")
        seen: list[str] = []
        for r in out:
            if r not in seen:
                seen.append(r)
        return seen[:3]

    # ------------------------------------------------------------------ public API
    def recommend_by_movie(
        self,
        seed: dict,
        limit: int = 8,
        dna: list | None = None,
        mood: str | None = None,
        exclude: Iterable[str] = (),
    ) -> list[dict]:
        skip = set(exclude) | {seed["id"]}
        scored = []
        for m in self.movies:
            if m["id"] in skip:
                continue
            ps = min(1.0, self.plot_sim(seed["id"], m["id"]) / 0.3)
            gs = self.genre_sim(seed, m)
            ms = (1.0 if mood in m["mood"] else 0.2) if mood else (
                len([x for x in m["mood"] if x in seed["mood"]]) / min(2, len(seed["mood"]))
            )
            raw = 0.4 * ps + 0.28 * gs + 0.12 * ms + 0.12 * 0.55 + 0.08 * (m["rating"] / 10)
            scored.append((m, raw, ps, gs))
        scored.sort(key=lambda x: -x[1])
        return [
            {
                "movie": m,
                "matchPct": self._pct(raw),
                "reasons": self._reasons(seed, m, ps, gs, mood, dna),
            }
            for m, raw, ps, gs in scored[:limit]
        ]

    def recommend_for_taste(
        self,
        dna: list[dict],
        watched_ids: set[str],
        limit: int = 8,
        mood: str | None = None,
        moods: list[str] | None = None,
    ) -> list[dict]:
        moods = moods or []
        dna_map = {d["genre"]: d["pct"] for d in dna}

        def taste(m: dict) -> float:
            if not dna_map:
                return 0.55
            ws = [dna_map.get(g, 0) for g in m["genres"]]
            return sum(ws) / (len(ws) * 100) if ws else 0.0

        scored = []
        for m in self.movies:
            if m["id"] in watched_ids:
                continue
            ms = (1.0 if mood in m["mood"] else 0.2) if mood else (
                1.0 if any(x in m["mood"] for x in moods) else 0.4
            )
            raw = 0.35 * taste(m) + 0.2 * ms + 0.35 * (m["rating"] / 10) + 0.1 * (0.6 if m["type"] == "series" else 0.75)
            scored.append((m, raw))
        scored.sort(key=lambda x: -x[1])

        # diversify: max 3 picks per strongest DNA genre
        count: dict[str, int] = {}
        picked = []
        for m, raw in scored:
            key = next((d["genre"] for d in dna if d["genre"] in m["genres"]), m["genres"][0])
            if count.get(key, 0) >= 3:
                continue
            count[key] = count.get(key, 0) + 1
            picked.append((m, raw))
            if len(picked) >= limit:
                break

        if not picked:
            return []
        raws = [r for _, r in picked]
        lo, hi = min(raws), max(raws)
        return [
            {
                "movie": m,
                "matchPct": 88 if hi - lo < 1e-6 else round(65 + 30 * (raw - lo) / (hi - lo)),
                "reasons": self._reasons(None, m, 0, 0, mood, dna),
            }
            for m, raw in picked
        ]

    def mood_rank(self, mood: str, dna: list | None = None, limit: int = 12) -> list[dict]:
        dna = dna or []
        dna_map = {d["genre"]: d["pct"] for d in dna}

        def taste(m: dict) -> float:
            ws = [dna_map.get(g, 0) for g in m["genres"]] or [0]
            return sum(ws) / (len(ws) * 100) if dna_map else 0.5

        scored = sorted(
            self.movies,
            key=lambda m: -(0.4 * (1.0 if mood in m["mood"] else 0.15) + 0.25 * taste(m) + 0.2 * (m["rating"] / 10) + 0.15 * 0.6),
        )
        return [
            {"movie": m, "matchPct": self._pct(0.4 * (1.0 if mood in m["mood"] else 0.15) + 0.25 * taste(m) + 0.2 * (m["rating"] / 10) + 0.15 * 0.6)}
            for m in scored[:limit]
        ]

    def compromise(self, set_a: list[dict], set_b: list[dict], limit: int = 6) -> list[dict]:
        ids = {m["id"] for m in set_a + set_b}

        def side(m: dict, group: list[dict]) -> float:
            best_plot = max((self.plot_sim(s["id"], m["id"]) for s in group), default=0.0)
            avg_genre = sum(self.genre_sim(s, m) for s in group) / len(group)
            return 0.55 * min(1.0, best_plot / 0.3) + 0.3 * avg_genre + 0.15 * (m["rating"] / 10)

        scored = sorted(
            (m for m in self.movies if m["id"] not in ids),
            key=lambda m: -(side(m, set_a) + side(m, set_b)),
        )[:limit]
        out = []
        for m in scored:
            genres_a = {g for s in set_a for g in s["genres"]}
            genres_b = {g for s in set_b for g in s["genres"]}
            shared_g = [g for g in m["genres"] if g in genres_a and g in genres_b]
            themes_a = {t for s in set_a for t in s["themes"]}
            theme_hit = next((t for t in m["themes"] if t in themes_a and any(t in s["themes"] for s in set_b)), None)
            reasons = []
            if shared_g:
                reasons.append("you both lean " + " + ".join(shared_g[:2]))
            if theme_hit:
                reasons.append(f'shared theme: "{theme_hit}"')
            if m["rating"] >= 8.3:
                reasons.append(f"crowd-pleaser at {m['rating']:.1f}/10")
            out.append({
                "movie": m,
                "pctA": self._pct(side(m, set_a)),
                "pctB": self._pct(side(m, set_b)),
                "reasons": reasons[:3],
            })
        return out

    def retrieve(self, query: str, k: int = 8) -> list[dict]:
        q = tokenize(query)
        if not q:
            return []
        title_words = set()
        for m in self.movies:
            for w in tokenize(m["title"]):
                title_words.add(w)

        def score(m: dict) -> float:
            v = self.vec[m["id"]]
            s = sum(v.get(w, 0.0) for w in q)
            if any(w in title_words for w in q if len(w) > 3) and any(
                w in tokenize(m["title"]) for w in q if len(w) > 3
            ):
                s += 2.5
            return s

        ranked = sorted(self.movies, key=lambda m: -score(m))
        hits = [m for m in ranked if score(m) > 2.4][:k]
        if hits:
            return hits
        return ranked[:k]

    @staticmethod
    def taste_dna(watched: list[dict]) -> list[dict]:
        tally: dict[str, float] = {}
        for m in watched:
            w = 1 / len(m["genres"])
            for g in m["genres"]:
                tally[g] = tally.get(g, 0.0) + w
        total = sum(tally.values()) or 1.0
        ranked = sorted(tally.items(), key=lambda x: -x[1])[:5]
        return [{"genre": g, "pct": round(n / total * 100)} for g, n in ranked]

    def stats(self) -> dict:
        return {
            "total": len(self.movies),
            "movies": sum(1 for m in self.movies if m["type"] == "movie"),
            "series": sum(1 for m in self.movies if m["type"] == "series"),
            "genres": sorted({g for m in self.movies for g in m["genres"]}),
            "moods": sorted({x for m in self.movies for x in m["mood"]}),
        }
