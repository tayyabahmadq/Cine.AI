#!/usr/bin/env python3
"""Cine AI — offline model training & static artifact builder.

This is the *only* place where heavy math happens. It runs locally (or in CI),
then Cloudflare Pages serves the precomputed JSON + SVG posters as static files.
The browser never trains a model — it only looks up top-K neighbors in
milliseconds.

Pipeline
--------
    data/catalog.json
        |-- TF-IDF vectors over title/plot/themes/tone/genres
        |       -> item-item cosine similarity  (the "baseline" model)
        |
        |-- synthetic rating matrix (seeded, documented in README)
        |       -> regularized SGD matrix factorization
        |       -> latent item factors (k = 8) + train/test RMSE
        |       -> latent item-item cosine    (the "embedding" model)
        |
        |-- deterministic rating distributions (1-10 buckets)
        |-- top-K blended neighbor lists + human-readable reasons
        |-- procedural cinematic SVG poster per title

    -> public/data/{movies,similarity,model}.json
    -> public/assets/posters/<id>.svg

Usage:  python pipeline/build_artifacts.py
"""
from __future__ import annotations

import html
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cineai.engine import STOP  # noqa: E402

# ----------------------------------------------------------------- hyperparameters
K_FACTORS = 16
LEARNING_RATE = 0.008
REGULARIZATION = 0.06
EPOCHS = 40
N_USERS = 260
OBSERVATION_RATE = 0.6
TEST_RATE = 0.15
TOP_K = 12

MOODS = [
    "Dark", "Happy", "Chill", "Thriller", "Mind-Bending", "Emotional",
    "Romantic", "Epic", "Nostalgic", "Gritty", "Wholesome", "Mysterious",
]

MODEL_NOTES = {
    "ratingSource": (
        "Synthetic, seeded ratings derived from each title's aggregate score and "
        "simulated genre preferences. Swap in MovieLens CSV in this script to "
        "train on real data — no frontend changes are required."
    ),
    "cosineFormula": "cos(u, v) = (u . v) / (||u|| * ||v||)",
    "predictionFormula": "r_hat(u, i) = mu + b_u + b_i + p_u . q_i",
    "rmseFormula": "RMSE = sqrt( (1/N) * sum((r_ui - r_hat_ui)^2) )",
    "updateRule": (
        "e_ui = r_ui - r_hat_ui; b += eta*(e - lambda*b); "
        "p += eta*(e*q - lambda*p); q += eta*(e*p_old - lambda*q)"
    ),
}


# ----------------------------------------------------------------- text / tf-idf
def tokenize(text: str) -> list[str]:
    cleaned = "".join(c if c.isalnum() else " " for c in text.lower())
    return [w for w in cleaned.split() if len(w) >= 3 and w not in STOP]


def doc_tokens(movie: dict) -> list[str]:
    title = tokenize(movie["title"])
    return (
        title + title
        + tokenize(movie["plot"])
        + [t for theme in movie["themes"] for t in tokenize(theme)] * 2
        + tokenize(" ".join(movie["tone"]))
        + tokenize(" ".join(movie["genres"]))
        + tokenize(movie.get("studio", ""))
    )


def tfidf_vectors(movies: list[dict]) -> dict[str, dict[str, float]]:
    df: Counter[str] = Counter()
    bags: dict[str, Counter[str]] = {}
    for m in movies:
        bag = Counter(doc_tokens(m))
        bags[m["id"]] = bag
        df.update(bag.keys())
    n = len(movies)
    vectors: dict[str, dict[str, float]] = {}
    for m in movies:
        bag = bags[m["id"]]
        total = sum(bag.values()) or 1
        vec = {
            w: (c / total) * (math.log((n + 1) / (df[w] + 1)) + 1)
            for w, c in bag.items()
        }
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
        vectors[m["id"]] = {w: x / norm for w, x in vec.items()}
    return vectors


def sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    small, big = (a, b) if len(a) < len(b) else (b, a)
    return sum(v * big.get(w, 0.0) for w, v in small.items())


# ----------------------------------------------------------------- rating simulation
def stable_seed(text: str) -> int:
    return int.from_bytes(text.encode("utf-8"), "big") & 0xFFFFFFFF


def build_ratings(movies: list[dict]) -> dict:
    """Seeded synthetic user-item matrix with genre-driven taste profiles."""
    rng = random.Random(20261208)
    genres = sorted({g for m in movies for g in m["genres"]})
    users: list[dict] = []
    for u in range(N_USERS):
        favorites = set(rng.sample(genres, 3))
        raw = {g: rng.uniform(0.7, 1.3) if g in favorites else 0.05 for g in genres}
        total = sum(raw.values())
        taste = {g: v / total for g, v in raw.items()}
        users.append({"bias": rng.gauss(0, 0.8), "taste": taste, "seed": u})

    ratings: list[tuple[int, int, float]] = []
    held_out: list[tuple[int, int, float]] = []
    for u, user in enumerate(users):
        for i, m in enumerate(movies):
            if rng.random() > OBSERVATION_RATE:
                continue
            affinity = sum(user["taste"][g] for g in m["genres"]) / len(m["genres"])
            value = m["rating"] + (affinity - 0.42) * 11.0 + user["bias"] + rng.gauss(0, 0.55)
            value = min(10.0, max(1.0, value))
            row = (u, i, round(value * 2) / 2)
            (held_out if rng.random() < TEST_RATE else ratings).append(row)
    return {"users": users, "ratings": ratings, "test": held_out, "genres": genres}


# ----------------------------------------------------------------- matrix factorization
def train_mf(data: dict, n_items: int) -> dict:
    rng = random.Random(42)
    n_users = len(data["users"])
    mu = sum(r for _, _, r in data["ratings"]) / len(data["ratings"])

    p = [[rng.gauss(0, 0.08) for _ in range(K_FACTORS)] for _ in range(n_users)]
    q = [[rng.gauss(0, 0.08) for _ in range(K_FACTORS)] for _ in range(n_items)]
    bu = [0.0] * n_users
    bi = [0.0] * n_items

    for _ in range(EPOCHS):
        rng.shuffle(data["ratings"])
        for u, i, r in data["ratings"]:
            pred = mu + bu[u] + bi[i] + sum(p[u][f] * q[i][f] for f in range(K_FACTORS))
            err = r - pred
            bu[u] += LEARNING_RATE * (err - REGULARIZATION * bu[u])
            bi[i] += LEARNING_RATE * (err - REGULARIZATION * bi[i])
            for f in range(K_FACTORS):
                old = p[u][f]
                p[u][f] += LEARNING_RATE * (err * q[i][f] - REGULARIZATION * old)
                q[i][f] += LEARNING_RATE * (err * old - REGULARIZATION * q[i][f])

    def rmse(rows: list[tuple[int, int, float]], use_factors: bool) -> float:
        total = 0.0
        for u, i, r in rows:
            pred = mu + bu[u] + bi[i]
            if use_factors:
                pred += sum(p[u][f] * q[i][f] for f in range(K_FACTORS))
            total += (r - min(10.0, max(1.0, pred))) ** 2
        return math.sqrt(total / len(rows)) if rows else 0.0

    # Center item factors so cosine captures difference in taste, not shared positivity.
    means = [sum(q[i][f] for i in range(n_items)) / n_items for f in range(K_FACTORS)]
    centered = [[round(q[i][f] - means[f], 5) for f in range(K_FACTORS)] for i in range(n_items)]

    return {
        "factors": centered,
        "rmse": rmse(data["test"], True),
        "baselineRmse": rmse(data["test"], False),
        "trainRmse": rmse(data["ratings"], True),
        "mu": mu,
    }


def latent_cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


# ----------------------------------------------------------------- distributions
def rating_distribution(movie: dict) -> tuple[int, list[int]]:
    rng = random.Random(stable_seed(movie["id"]))
    count = int(1800 + rng.random() * 42000 + movie["rating"] * 900)
    sigma = 1.25 + (10 - movie["rating"]) * 0.12
    weights = [math.exp(-0.5 * ((b - movie["rating"]) / sigma) ** 2) for b in range(1, 11)]
    total_w = sum(weights)
    exact = [count * w / total_w for w in weights]
    buckets = [int(x) for x in exact]
    remainder = count - sum(buckets)
    order = sorted(range(10), key=lambda i: exact[i] - buckets[i], reverse=True)
    for i in order[:remainder]:
        buckets[i] += 1
    return count, buckets


# ----------------------------------------------------------------- explanations
def reasons(seed: dict, other: dict, story: float, genre: float) -> list[str]:
    out: list[str] = []
    shared = [g for g in seed["genres"] if g in other["genres"]]
    if shared:
        out.append("shares " + " + ".join(shared[:2]) + " DNA")
    shared_themes = [t for t in seed["themes"] if t in other["themes"]]
    if len(shared_themes) >= 2:
        out.append(f'both explore "{shared_themes[0]}" and "{shared_themes[1]}"')
    elif shared_themes:
        out.append(f'both explore "{shared_themes[0]}"')
    elif story >= 0.45:
        out.append(f"{round(story * 100)}% story-overlap with {seed['title']}")
    elif genre >= 0.6:
        out.append(f"close {seed['genres'][0]} cousin of {seed['title']}")
    if seed.get("studio") and seed["studio"] == other.get("studio"):
        out.append(f"both {seed['studio'].capitalize()} stories")
    hit = next((x for x in seed["mood"] if x in other["mood"]), None)
    if hit:
        out.append(f"matches its {hit.lower()} energy")
    if other["rating"] >= 8.4:
        out.append(f"highly rated ({other['rating']:.1f}/10)")
    seen: list[str] = []
    for r in out:
        if r not in seen:
            seen.append(r)
    return seen[:3]


# ----------------------------------------------------------------- poster generation
def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def poster_svg(movie: dict, count: int) -> str:
    seed = stable_seed(movie["id"])
    rng = random.Random(seed)
    hue = 185 + (seed % 34) - 17
    accent = f"hsl({hue} 100% 62%)"
    deep = f"hsl({hue} 72% 18%)"
    title_words = movie["title"].upper().replace(":", "").split()
    lines: list[str] = []
    current = ""
    for word in title_words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > 15 and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    lines = lines[:4]
    longest = max(len(line) for line in lines)
    font = 44 if len(lines) <= 2 and longest <= 14 else (38 if longest <= 14 else 31)
    line_height = font + 6
    title_start = 340 + (4 - len(lines)) * 16
    rating_y = title_start + len(lines) * line_height + 10
    title_svg = "".join(
        f'<tspan x="40" y="{title_start + idx * line_height}">{esc(line)}</tspan>'
        for idx, line in enumerate(lines)
    )
    shapes = []
    for _ in range(5):
        cx, cy = rng.randint(40, 360), rng.randint(60, 300)
        r = rng.randint(30, 130)
        shapes.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" '
            f'stroke="{accent}" stroke-opacity="{rng.uniform(0.08, 0.22):.2f}" '
            f'stroke-width="{rng.choice([1, 2, 3])}"/>'
        )
    grain = "".join(
        f'<circle cx="{rng.randint(0, 400)}" cy="{rng.randint(0, 600)}" r="1" '
        f'fill="{accent}" opacity="{rng.uniform(0.05, 0.25):.2f}"/>'
        for _ in range(90)
    )
    chips = "".join(
        f'<text x="{40 + idx * 116}" y="548" fill="{accent}" '
        f'font-size="12" font-family="ui-monospace,monospace" letter-spacing="1.5">'
        f'{esc(g[:11].upper())}</text>'
        for idx, g in enumerate(movie["genres"][:3])
    )
    kind = "SERIES" if movie["type"] == "series" else "FEATURE"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 600" width="400" height="600" role="img" aria-label="{esc(movie['title'])} poster">
  <title>{esc(movie['title'])} ({movie['year']}) — Cine AI poster</title>
  <desc>Procedurally generated cinematic poster for {esc(movie['title'])}. {esc(', '.join(movie['genres']))}.</desc>
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#020306"/>
      <stop offset="0.55" stop-color="{deep}"/>
      <stop offset="1" stop-color="#010204"/>
    </linearGradient>
    <linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#000" stop-opacity="0"/>
      <stop offset="1" stop-color="#000" stop-opacity="0.96"/>
    </linearGradient>
  </defs>
  <rect width="400" height="600" fill="url(#bg)"/>
  {''.join(shapes)}
  {grain}
  <rect x="0" y="250" width="400" height="350" fill="url(#fade)"/>
  <rect x="0" y="0" width="400" height="5" fill="{accent}"/>
  <text x="40" y="48" fill="{accent}" font-size="13" font-family="ui-monospace,monospace" letter-spacing="5">CINE AI</text>
  <text x="360" y="48" fill="#ffffff" opacity="0.55" font-size="11" font-family="ui-monospace,monospace" text-anchor="end" letter-spacing="2">{movie['year']}</text>
  <path d="M40 74 H360" stroke="{accent}" stroke-opacity="0.35"/>
  <text x="40" y="296" fill="{accent}" font-size="11" font-family="ui-monospace,monospace" letter-spacing="3">{kind} / {esc(movie['language'].upper())}</text>
  <text x="40" y="{title_start}" fill="#f4fbff" font-family="Inter,Arial,sans-serif" font-weight="800" font-size="{font}" letter-spacing="-1">{title_svg}</text>
  <text x="40" y="{rating_y}" fill="#ffffff" opacity="0.55" font-size="12" font-family="ui-monospace,monospace">★ {movie['rating']:.1f}  ·  {movie['runtime']} MIN  ·  {count // 1000}k RATINGS</text>
  <path d="M40 532 H360" stroke="{accent}" stroke-opacity="0.35"/>
  {chips}
</svg>
'''


def favicon_svg() -> str:
    return '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <title>Cine AI</title>
  <rect width="64" height="64" rx="14" fill="#03060a"/>
  <rect x="4" y="4" width="56" height="56" rx="11" fill="none" stroke="#00e5ff" stroke-opacity="0.6" stroke-width="2"/>
  <circle cx="32" cy="32" r="18" fill="none" stroke="#00e5ff" stroke-width="3"/>
  <path d="M32 14 A18 18 0 0 1 50 32" fill="none" stroke="#22d3ee" stroke-width="3"/>
  <circle cx="32" cy="32" r="5" fill="#00e5ff"/>
  <path d="M32 32 L46 22" stroke="#00e5ff" stroke-width="3" stroke-linecap="round"/>
</svg>
'''


def og_svg(total: int) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 630" width="1200" height="630">
  <title>Cine AI — Watch what you love, understand why</title>
  <rect width="1200" height="630" fill="#02060a"/>
  <circle cx="1010" cy="100" r="330" fill="none" stroke="#00e5ff" stroke-opacity="0.16" stroke-width="3"/>
  <circle cx="1010" cy="100" r="230" fill="none" stroke="#00e5ff" stroke-opacity="0.25" stroke-width="2"/>
  <circle cx="150" cy="600" r="280" fill="none" stroke="#22d3ee" stroke-opacity="0.12" stroke-width="3"/>
  <rect x="0" y="0" width="1200" height="8" fill="#00e5ff"/>
  <text x="88" y="130" fill="#00e5ff" font-size="28" font-family="ui-monospace,monospace" letter-spacing="9">CINE AI / RECOMMENDER LAB</text>
  <text x="84" y="270" fill="#f2fbff" font-size="92" font-family="Inter,Arial,sans-serif" font-weight="800">Watch what you love.</text>
  <text x="84" y="375" fill="#00e5ff" font-size="92" font-family="Inter,Arial,sans-serif" font-weight="800">Understand why.</text>
  <text x="88" y="465" fill="#a9c3cf" font-size="30" font-family="Inter,Arial,sans-serif">Cosine similarity · latent taste vectors · rating distributions</text>
  <text x="88" y="560" fill="#00e5ff" font-size="24" font-family="ui-monospace,monospace">{total} TITLES  ·  ZERO SIGN-UP  ·  STATIC EDGE SITE</text>
</svg>
'''


# ----------------------------------------------------------------- orchestration
def main() -> None:
    catalog_path = ROOT / "data" / "catalog.json"
    movies = json.loads(catalog_path.read_text(encoding="utf-8"))
    n = len(movies)
    ids = [m["id"] for m in movies]
    index = {mid: i for i, mid in enumerate(ids)}

    print(f"[1/6] TF-IDF over {n} documents ...")
    vectors = tfidf_vectors(movies)
    cosine: dict[str, dict[str, float]] = {mid: {} for mid in ids}
    for a in range(n):
        va = vectors[ids[a]]
        for b in range(a + 1, n):
            score = sparse_cosine(va, vectors[ids[b]])
            if score > 0.008:
                cosine[ids[a]][ids[b]] = score
                cosine[ids[b]][ids[a]] = score

    print(f"[2/6] Seeded rating matrix ({N_USERS} users) ...")
    ratings = build_ratings(movies)
    print(f"       {len(ratings['ratings'])} train / {len(ratings['test'])} test ratings")

    print(f"[3/6] SGD matrix factorization (k={K_FACTORS}, {EPOCHS} epochs) ...")
    mf = train_mf(ratings, n)
    print(f"       RMSE {mf['rmse']:.4f} (bias-only baseline {mf['baselineRmse']:.4f})")

    print("[4/6] Rating distributions + posters ...")
    poster_dir = ROOT / "public" / "assets" / "posters"
    poster_dir.mkdir(parents=True, exist_ok=True)
    enriched: list[dict] = []
    counts: dict[str, int] = {}
    for i, m in enumerate(movies):
        count, buckets = rating_distribution(m)
        counts[m["id"]] = count
        poster = f"assets/posters/{m['id']}.svg"
        (poster_dir / f"{m['id']}.svg").write_text(
            poster_svg(m, count), encoding="utf-8"
        )
        item = dict(m)
        item.update({
            "poster": poster,
            "ratingCount": count,
            "ratingDistribution": buckets,
            "latent": mf["factors"][i],
            "popularity": round(min(100, count / 450), 1),
        })
        enriched.append(item)

    print("[5/6] Top-K similarity artifacts ...")
    similarity: dict[str, list[dict]] = {}
    for a, seed in enumerate(movies):
        rows = []
        for b, other in enumerate(movies):
            if a == b:
                continue
            story = cosine[ids[a]].get(ids[b], 0.0)
            story_norm = min(1.0, story / 0.32)
            latent_raw = latent_cosine(mf["factors"][a], mf["factors"][b])
            latent_score = (latent_raw + 1.0) / 2.0
            # Cold-start shrinkage: noisy, low-volume titles are pulled toward neutral.
            shrink = counts[ids[b]] / (counts[ids[b]] + 400)
            latent_score *= 0.45 + 0.55 * shrink
            inter = len(set(seed["genres"]) & set(other["genres"]))
            union = len(set(seed["genres"]) | set(other["genres"])) or 1
            genre = min(1.0, inter / union + (0.15 if seed["genres"][0] == other["genres"][0] else 0))
            studio = 1.0 if seed.get("studio") and seed["studio"] == other.get("studio") else 0.0
            blend = (
                0.48 * story_norm + 0.28 * latent_score + 0.10 * genre
                + 0.08 * studio + 0.06 * (other["rating"] / 10)
            )
            rows.append({
                "id": ids[b],
                "cosine": round(story, 4),
                "storyScore": round(story_norm, 4),
                "latentCosine": round(latent_raw, 4),
                "latentScore": round(latent_score, 4),
                "genreScore": round(genre, 4),
                "studioScore": studio,
                "blend": round(blend, 4),
                "matchPct": max(41, min(99, round(50 + 49 * blend))),
                "reasons": reasons(seed, other, story_norm, genre),
            })
        rows.sort(key=lambda r: -r["blend"])
        similarity[ids[a]] = rows[:TOP_K]

    assets = ROOT / "public" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "favicon.svg").write_text(favicon_svg(), encoding="utf-8")
    (assets / "og-image.svg").write_text(og_svg(n), encoding="utf-8")

    print("[6/6] Writing static JSON bundles ...")
    data_dir = ROOT / "public" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_json(data_dir / "movies.json", enriched)
    write_json(data_dir / "similarity.json", similarity)

    genre_counts = Counter(g for m in movies for g in m["genres"])
    mood_counts = Counter(x for m in movies for x in m["mood"])
    global_dist = [sum(m["ratingDistribution"][i] for m in enriched) for i in range(10)]
    model = {
        "name": "cine-ai-hybrid-v1",
        "trainedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "catalogSize": n,
        "movies": sum(1 for m in movies if m["type"] == "movie"),
        "series": sum(1 for m in movies if m["type"] == "series"),
        "genres": dict(sorted(genre_counts.items())),
        "moods": dict(sorted(mood_counts.items())),
        "globalDistribution": global_dist,
        "totalRatings": sum(counts.values()),
        "topK": TOP_K,
        "tfidf": {
            "documents": n,
            "vocabulary": len(set().union(*[set(v) for v in vectors.values()])),
            "weighting": "tf * (log((N+1)/(df+1)) + 1), L2-normalized",
        },
        "factorization": {
            "factors": K_FACTORS,
            "learningRate": LEARNING_RATE,
            "regularization": REGULARIZATION,
            "epochs": EPOCHS,
            "users": N_USERS,
            "observations": len(ratings["ratings"]) + len(ratings["test"]),
            "trainRows": len(ratings["ratings"]),
            "testRows": len(ratings["test"]),
            "trainRmse": round(mf["trainRmse"], 4),
            "testRmse": round(mf["rmse"], 4),
            "biasOnlyRmse": round(mf["baselineRmse"], 4),
            "improvementPct": round((mf["baselineRmse"] - mf["rmse"]) / mf["baselineRmse"] * 100, 1),
        },
        "blend": {
            "story": 0.48, "latent": 0.28, "genre": 0.10, "studio": 0.08,
            "quality": 0.06, "coldStartFloor": 400,
        },
        "notes": MODEL_NOTES,
        "moodList": MOODS,
    }
    write_json(data_dir / "model.json", model)
    print(f"Done. {n} posters, {n} top-K lists, {model['totalRatings']:,} simulated ratings.")


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
