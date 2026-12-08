"""Merge the original Cine AI catalog with the expanded online directory.

Usage (from the repo root):
    python tools/build_catalog.py

Reads:
    catalog_data.py       original 100 titles (committed in the first commit)
    data/new_titles.py    curated directory expansion

Writes:
    data/catalog.json     single source of truth for the static site + pipeline
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catalog_data import MOVIES as ORIGINAL_TITLES  # noqa: E402
from data.new_titles import NEW_TITLES  # noqa: E402

REQUIRED = {
    "id", "title", "year", "type", "genres", "mood", "tone",
    "themes", "plot", "rating", "runtime", "director", "cast", "language",
}

# Lightweight metadata enrichment: known animation studios give the story
# vectors a "Pixar / Disney / DreamWorks" signal, so franchise cousins surface.
STUDIOS = {
    "pixar": {
        "toy-story", "toy-story-2", "toy-story-3", "toy-story-4", "monsters-inc",
        "a-bugs-life", "finding-nemo", "finding-dory", "the-incredibles",
        "ratatouille", "up", "wall-e", "coco", "inside-out", "inside-out-2",
        "soul", "the-good-dinosaur",
    },
    "disney": {
        "spirited-away", "frozen", "zootopia", "tangled", "moana", "the-lion-king",
        "aladdin", "beauty-and-the-beast",
    },
    "dreamworks": {"shrek", "shrek-2", "how-to-train-your-dragon"},
}


def clean(movie: dict) -> dict:
    out = dict(movie)
    for key in ("themes", "tone", "genres", "mood", "cast"):
        out[key] = [str(x).strip() for x in out[key] if str(x).strip()]
    out["title"] = out["title"].strip()
    out["plot"] = out["plot"].strip()
    return out


def main() -> None:
    seen: dict[str, dict] = {}
    for movie in [*ORIGINAL_TITLES, *NEW_TITLES]:
        missing = REQUIRED - set(movie)
        if missing:
            raise ValueError(f"{movie.get('id')}: missing fields {sorted(missing)}")
        item = clean(movie)
        studio = next((name for name, ids in STUDIOS.items() if item["id"] in ids), "")
        if studio:
            item["studio"] = studio
        if item["id"] in seen:
            raise ValueError(f"duplicate id: {item['id']}")
        seen[item["id"]] = item

    catalog = list(seen.values())
    dest = ROOT / "data" / "catalog.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    movies = sum(1 for m in catalog if m["type"] == "movie")
    print(f"catalog.json: {len(catalog)} titles ({movies} movies, {len(catalog) - movies} series)")
    print("genres:", ", ".join(sorted({g for m in catalog for g in m["genres"]})))


if __name__ == "__main__":
    main()
