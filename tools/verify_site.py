#!/usr/bin/env python3
"""CI check: validate the committed static artifacts before deployment.

Runs in GitHub Actions and locally:
    python tools/verify_site.py

Fails loudly if JSON is broken, posters are missing, or the catalog and
similarity artifacts disagree.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public"


def load(name: str) -> object:
    path = PUBLIC / "data" / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"FAIL: cannot parse {path.relative_to(ROOT)}: {exc}") from exc


def main() -> None:
    for required in ("index.html", "styles.css", "app.js", "robots.txt", "sitemap.xml"):
        if not (PUBLIC / required).is_file():
            raise SystemExit(f"FAIL: missing public/{required}")

    movies = load("movies.json")
    similarity = load("similarity.json")
    model = load("model.json")

    if not isinstance(movies, list) or not movies:
        raise SystemExit("FAIL: movies.json is empty or not a list")
    ids = {m["id"] for m in movies}
    if len(ids) != len(movies):
        raise SystemExit("FAIL: duplicate movie ids")

    missing = [m["id"] for m in movies if not (PUBLIC / m["poster"]).is_file()]
    if missing:
        raise SystemExit(f"FAIL: {len(missing)} posters missing, e.g. {missing[:5]}")

    if set(similarity) != ids:
        raise SystemExit("FAIL: similarity.json keys do not match catalog ids")
    for mid, rows in similarity.items():
        if not rows or len(rows) > 12:
            raise SystemExit(f"FAIL: bad top-K list for {mid}")
        for row in rows:
            if row["id"] not in ids or row["id"] == mid:
                raise SystemExit(f"FAIL: invalid neighbour {row['id']} for {mid}")
            if not 0 <= row["blend"] <= 1:
                raise SystemExit(f"FAIL: out-of-range blend for {mid} -> {row['id']}")

    if model.get("catalogSize") != len(movies):
        raise SystemExit("FAIL: model.json catalogSize mismatch")
    f = model.get("factorization", {})
    if not (0 < f.get("testRmse", 0) < f.get("biasOnlyRmse", 9)):
        raise SystemExit("FAIL: latent model must beat the baseline RMSE")

    print(f"OK: {len(movies)} titles, {len(ids)} poster sets, "
          f"{sum(len(v) for v in similarity.values())} similarity rows, "
          f"RMSE {f['testRmse']} < baseline {f['biasOnlyRmse']}")


if __name__ == "__main__":
    main()
