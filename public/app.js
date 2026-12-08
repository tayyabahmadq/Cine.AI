/* ============================================================
   Cine AI — static frontend
   Reads precomputed artifacts. No backend, no sign-up, no API keys.
   ============================================================ */
(() => {
  "use strict";

  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
  const LS_LIKED = "cineai.liked.v1";
  const LS_QUERIES = "cineai.queries.v1";

  const state = {
    movies: [], byId: {}, sim: {}, model: null,
    seedId: null, labId: "toy-story", liked: [],
    mood: "Dark", histScope: "movie", taIndex: -1,
    dirLimit: 48, distHistory: 0,
  };

  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
  const num = (n) => Number(n || 0).toLocaleString("en-US");
  const norm = (s) => String(s || "").toLowerCase().normalize("NFKD").replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
  const store = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
  const save = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode */ } };

  /* ---------------------------------------------------------- data */
  async function loadData() {
    const [movies, sim, model] = await Promise.all([
      fetch("data/movies.json").then((r) => r.json()),
      fetch("data/similarity.json").then((r) => r.json()),
      fetch("data/model.json").then((r) => r.json()),
    ]);
    state.movies = movies;
    state.byId = Object.fromEntries(movies.map((m) => [m.id, m]));
    state.sim = sim;
    state.model = model;
  }

  /* ---------------------------------------------------------- helpers */
  function poster(m, cls = "", eager = false) {
    return `<img class="${cls}" src="${esc(m.poster)}" alt="${esc(m.title)} poster" loading="${eager ? "eager" : "lazy"}">`;
  }

  function resolveTitle(query) {
    const q = norm(query);
    if (!q) return null;
    if (state.byId[q]) return state.byId[q];
    const exact = state.movies.find((m) => norm(m.title) === q);
    if (exact) return exact;
    const partial = state.movies.find((m) => norm(m.title).includes(q) || q.includes(norm(m.title)));
    if (partial) return partial;
    const words = q.split(" ").filter((w) => w.length > 2);
    let best = null, bestScore = 0;
    for (const m of state.movies) {
      const t = norm(m.title);
      const score = words.filter((w) => t.includes(w)).length / Math.max(1, words.length);
      if (score > bestScore) { best = m; bestScore = score; }
    }
    return bestScore >= 0.6 ? best : null;
  }

  function logNoMatch(query) {
    const rows = store(LS_QUERIES, []);
    rows.unshift({ q: String(query).slice(0, 120), at: new Date().toISOString() });
    save(LS_QUERIES, rows.slice(0, 50));
  }

  function cardHtml(m, rec, showBars = true) {
    const liked = state.liked.includes(m.id);
    const sub = rec?.reasons?.[0] || `${m.genres.join(" · ")} · ${m.rating.toFixed(1)}★`;
    const bars = rec && showBars ? `<div class="card-bars" title="story ${Math.round(rec.storyScore * 100)}% · latent ${Math.round(rec.latentScore * 100)}%">
        <span class="mini-bar"><i style="width:${Math.round(rec.storyScore * 100)}%"></i></span>
        <span class="mini-bar"><i class="b" style="width:${Math.round(rec.latentScore * 100)}%"></i></span>
      </div>` : "";
    return `<article class="card" data-id="${esc(m.id)}" tabindex="0" role="button" aria-label="Find movies similar to ${esc(m.title)}">
      <div class="card-art">
        ${poster(m)}
        ${rec ? `<span class="pct">${rec.matchPct}%</span>` : ""}
        <div class="card-actions">
          <button class="icon-btn ${liked ? "on" : ""}" data-like="${esc(m.id)}" title="${liked ? "Remove from" : "Add to"} My Taste" aria-label="${liked ? "Remove from" : "Add to"} My Taste">${liked ? "✓" : "+"}</button>
        </div>
        <div class="card-overlay">${esc(m.title)}<small>${m.year} · ${esc(m.genres[0])}${m.type === "series" ? " · Series" : ""}</small></div>
      </div>
      <div class="card-title">${esc(m.title)}</div>
      <div class="card-sub">${esc(sub)}</div>
      ${bars}
    </article>`;
  }

  /* ---------------------------------------------------------- tabs */
  function showTab(name) {
    if (!$(`#view-${name}`)) return;
    $$(".tab").forEach((t) => {
      const on = t.dataset.tab === name;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", String(on));
    });
    $$("main > section").forEach((s) => { s.hidden = s.id !== `view-${name}`; });
    if (location.hash.slice(1) !== name) history.replaceState(null, "", `#${name}`);
  }

  /* ---------------------------------------------------------- discover */
  function setSeed(id, scroll = false) {
    const m = state.byId[id];
    if (!m) return;
    const t0 = performance.now();
    state.seedId = id;
    state.labId = id;
    const recs = state.sim[id] || [];
    renderHero(m, recs);
    renderRecs(recs);
    renderLab();
    if ($("#labSeed")) $("#labSeed").value = id;
    const ms = (performance.now() - t0).toFixed(1);
    $("#recMeta").textContent = `${recs.length} neighbours · ${ms} ms lookup · read-only`;
    if (scroll) $("#recGrid").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderHero(m, recs) {
    const top = recs[0];
    const liked = state.liked.includes(m.id);
    $("#hero").innerHTML = `
      ${poster(m, "hero-poster", true)}
      <div>
        <div class="hero-kicker">Query resolved / nearest-neighbour report</div>
        <h3>${esc(m.title)} ${top ? `<span class="match-badge">${top.matchPct}% MATCH</span>` : ""}</h3>
        <div class="hero-chips">
          ${m.genres.map((g) => `<span class="chip">${esc(g)}</span>`).join("")}
          ${m.mood.slice(0, 2).map((x) => `<span class="chip alt">${esc(x)}</span>`).join("")}
          <span class="chip">${m.year} · ${m.runtime} min${m.type === "series" ? "/ep" : ""} · ${m.rating.toFixed(1)}★</span>
        </div>
        <p class="hero-plot">${esc(m.plot)}</p>
        <div class="hero-actions">
          <button class="btn btn-primary" id="heroLab">Inspect the maths →</button>
          <button class="btn btn-ghost" id="heroLike">${liked ? "✓ In My Taste" : "+ Add to My Taste"}</button>
          <button class="btn btn-ghost" id="heroChat">Ask the curator</button>
        </div>
        ${top ? `<div class="insight-strip">
          <div class="insight"><div class="k">Closest title</div><div class="v small-v">${esc(state.byId[top.id]?.title || top.id)}</div></div>
          <div class="insight"><div class="k">Story cosine</div><div class="v">${top.cosine.toFixed(3)}</div></div>
          <div class="insight"><div class="k">Latent cosine</div><div class="v blue">${top.latentCosine.toFixed(3)}</div></div>
          <div class="insight"><div class="k">Blended score</div><div class="v white">${top.blend.toFixed(3)}</div></div>
        </div>` : ""}
      </div>`;
    $("#heroLab").onclick = () => showTab("lab");
    $("#heroLike").onclick = () => toggleLike(m.id);
    $("#heroChat").onclick = () => { showTab("curator"); sendChat(`What is ${m.title} about?`); };
  }

  function renderRecs(recs) {
    $("#recCount").textContent = `— ${recs.length} computed from ${num(state.model.totalRatings)} ratings`;
    $("#recGrid").innerHTML = recs.length
      ? recs.map((r) => cardHtml(state.byId[r.id], r)).join("")
      : `<div class="empty">No neighbours were precomputed for this title.</div>`;
  }

  function findSimilar(query) {
    const m = resolveTitle(query);
    if (!m) {
      logNoMatch(query);
      $("#recGrid").innerHTML = `<div class="empty">“${esc(query)}” isn't in the ${state.movies.length}-title index. Check the <a href="#directory" style="color:var(--cyan)">Directory</a> or try a title like Toy Story.</div>`;
      $("#recMeta").textContent = "no match · query stored locally only";
      return;
    }
    setSeed(m.id, true);
  }

  function renderTypeahead(query) {
    const box = $("#typeahead");
    const q = norm(query);
    const matches = q ? state.movies.filter((m) => norm(m.title).includes(q)).slice(0, 7) : [];
    state.taIndex = -1;
    if (!matches.length) { box.hidden = true; box.innerHTML = ""; return; }
    box.innerHTML = matches.map((m, i) => `<button role="option" data-i="${i}" data-id="${esc(m.id)}">
        ${poster(m)}<span><span class="ty-title">${esc(m.title)}</span><br><span class="ty-sub">${m.year} · ${esc(m.genres.slice(0, 2).join(" / "))}</span></span>
      </button>`).join("");
    box.hidden = false;
    $("#seedInput").setAttribute("aria-expanded", "true");
  }

  /* ---------------------------------------------------------- directory */
  function filtered() {
    const q = norm($("#dirSearch").value);
    const genre = $("#dirGenre").value, type = $("#dirType").value, mood = $("#dirMood").value;
    const sort = $("#dirSort").value;
    let rows = state.movies.filter((m) => {
      if (genre && !m.genres.includes(genre)) return false;
      if (type && m.type !== type) return false;
      if (mood && !m.mood.includes(mood)) return false;
      if (q && !norm(`${m.title} ${m.director} ${m.themes.join(" ")} ${m.cast.join(" ")} ${m.genres.join(" ")}`).includes(q)) return false;
      return true;
    });
    const sorters = {
      rating: (a, b) => b.rating - a.rating,
      popular: (a, b) => b.ratingCount - a.ratingCount,
      new: (a, b) => b.year - a.year,
      old: (a, b) => a.year - b.year,
      az: (a, b) => a.title.localeCompare(b.title),
    };
    return rows.sort(sorters[sort] || sorters.rating);
  }

  function renderDirectory() {
    const rows = filtered();
    $("#dirCount").textContent = `— ${rows.length} of ${state.movies.length}`;
    const shown = rows.slice(0, state.dirLimit);
    $("#dirGrid").innerHTML = shown.length ? shown.map((m) => cardHtml(m, null, false)).join("") : `<div class="empty">Nothing matches those filters.</div>`;
    $("#dirMore").hidden = shown.length >= rows.length;
  }

  /* ---------------------------------------------------------- mood */
  function moodRank(mood) {
    return state.movies.map((m) => {
      const fit = m.mood.includes(mood) ? 1 : 0;
      const score = 0.50 * fit + 0.24 * (m.rating / 10) + 0.16 * (m.popularity / 100) + 0.10 * (m.mood.length / 3);
      return { m, pct: Math.round(50 + 49 * Math.min(1, score)) };
    }).sort((a, b) => b.pct - a.pct).slice(0, 18);
  }

  function renderMood() {
    $("#moodRow").innerHTML = state.model.moodList.map((mood) =>
      `<button class="mood ${mood === state.mood ? "active" : ""}" data-mood="${esc(mood)}">${esc(mood)}</button>`).join("");
    $$("#moodRow .mood").forEach((b) => b.onclick = () => { state.mood = b.dataset.mood; renderMood(); });
    $("#moodTitle").textContent = `${state.mood} picks`;
    $("#moodGrid").innerHTML = moodRank(state.mood).map(({ m, pct }) =>
      cardHtml(m, { matchPct: pct, storyScore: m.mood.includes(state.mood) ? 1 : 0.25, latentScore: m.popularity / 100, reasons: [`fits a ${state.mood.toLowerCase()} night`] }, false)).join("");
  }

  /* ---------------------------------------------------------- taste */
  function toggleLike(id) {
    const i = state.liked.indexOf(id);
    if (i >= 0) state.liked.splice(i, 1); else state.liked.push(id);
    save(LS_LIKED, state.liked);
    $(`#hero`) && state.seedId && renderHero(state.byId[state.seedId], state.sim[state.seedId] || []);
    renderTaste();
    $$( `[data-like="${id}"]`).forEach((b) => {
      const on = state.liked.includes(id);
      b.classList.toggle("on", on);
      b.textContent = on ? "✓" : "+";
    });
  }

  function renderTaste() {
    const liked = state.liked.map((id) => state.byId[id]).filter(Boolean);
    $("#likedChips").innerHTML = liked.length
      ? liked.map((m) => `<span class="chip alt">${esc(m.title)} <button class="link-btn" data-remove="${esc(m.id)}" aria-label="Remove ${esc(m.title)}">×</button></span>`).join("")
      : `<span class="muted">Nothing yet — add a film from any card.</span>`;
    $$("[data-remove]").forEach((b) => b.onclick = () => toggleLike(b.dataset.remove));

    if (!liked.length) {
      $("#tasteDna").innerHTML = `<span class="muted">Add two or three titles to see your taste vector.</span>`;
      $("#tasteGrid").innerHTML = `<div class="empty">Add a few liked titles to build your profile.</div>`;
      $("#tasteMeta").textContent = "";
      return;
    }

    const tally = {};
    liked.forEach((m) => m.genres.forEach((g) => { tally[g] = (tally[g] || 0) + 1 / m.genres.length; }));
    const total = Object.values(tally).reduce((a, b) => a + b, 0) || 1;
    const top = Object.entries(tally).sort((a, b) => b[1] - a[1]).slice(0, 5);
    $("#tasteDna").innerHTML = top.map(([g, n]) => `<div class="dna-row"><span>${esc(g)}</span><span class="track"><i style="width:${Math.round(n / total * 100)}%"></i></span><span class="pct">${Math.round(n / total * 100)}%</span></div>`).join("");

    const scores = {}, hits = {};
    liked.forEach((m) => (state.sim[m.id] || []).forEach((r) => {
      scores[r.id] = (scores[r.id] || 0) + r.blend;
      (hits[r.id] ||= []).push(r);
    }));
    const ids = new Set(liked.map((m) => m.id));
    const ranked = Object.entries(scores)
      .filter(([id]) => !ids.has(id))
      .map(([id, sum]) => ({ id, score: sum / liked.length, hit: hits[id][0] }))
      .sort((a, b) => b.score - a.score).slice(0, 12);
    $("#tasteGrid").innerHTML = ranked.length
      ? ranked.map(({ id, score, hit }) => cardHtml(state.byId[id], {
          matchPct: Math.max(41, Math.min(99, Math.round(50 + 49 * score))),
          storyScore: hit.storyScore, latentScore: hit.latentScore,
          reasons: hit.reasons,
        })).join("")
      : `<div class="empty">Not enough overlap yet — try adding another title.</div>`;

    const noMatches = store(LS_QUERIES, []).length;
    $("#tasteMeta").textContent = `${liked.length} seed${liked.length > 1 ? "s" : ""} · ${noMatches} no-match queries stored locally`;
  }

  function populatePairs() {
    const options = state.movies.map((m) => `<option value="${esc(m.id)}">${esc(m.title)} (${m.year})</option>`).join("");
    $("#pairA").innerHTML = `<option value="">Choose first…</option>${options}`;
    $("#pairB").innerHTML = `<option value="">Choose second…</option>${options}`;
    if (state.liked.length) {
      $("#pairA").value = state.liked[0];
      if (state.liked.length > 1) $("#pairB").value = state.liked[1];
    }
  }

  function renderPair() {
    const a = $("#pairA").value, b = $("#pairB").value;
    if (!a || !b || a === b) {
      $("#pairGrid").innerHTML = `<div class="empty">Pick two different titles.</div>`;
      return;
    }
    const mapA = Object.fromEntries((state.sim[a] || []).map((r) => [r.id, r.blend]));
    const mapB = Object.fromEntries((state.sim[b] || []).map((r) => [r.id, r.blend]));
    const skip = new Set([a, b]);
    const ranked = state.movies.filter((m) => !skip.has(m.id)).map((m) => {
      const x = mapA[m.id] ?? 0.10, y = mapB[m.id] ?? 0.10;
      return { m, score: Math.min(x, y) * 0.65 + (x + y) / 2 * 0.35, x, y };
    }).sort((p, q) => q.score - p.score).slice(0, 6);
    $("#pairGrid").innerHTML = ranked.map(({ m, score, x, y }) => cardHtml(m, {
      matchPct: Math.max(41, Math.min(99, Math.round(50 + 49 * score))),
      storyScore: x, latentScore: y,
      reasons: ["works for both tastes"],
    }, false)).join("");
  }

  /* ---------------------------------------------------------- lab */
  function renderLab() {
    const id = state.labId || state.seedId || "toy-story";
    const m = state.byId[id];
    if (!m || !state.model) return;
    $("#labSeed").value = id;
    const f = state.model.factorization;
    $("#formulaGrid").innerHTML = [
      ["Item–item cosine", state.model.notes.cosineFormula, "TF‑IDF vectors over plot, themes, tone, genres and studio; L2‑normalized."],
      ["Rating prediction", state.model.notes.predictionFormula, "Biases plus the inner product of user and item latent factors."],
      ["SGD update", state.model.notes.updateRule, `η = ${f.learningRate}, λ = ${f.regularization}, ${f.epochs} epochs.`],
      ["Evaluation", state.model.notes.rmseFormula, "Held-out test split; lower is better."],
    ].map(([name, eq, desc]) => `<div class="formula"><div class="name">${esc(name)}</div><div class="eq">${esc(eq)}</div><div class="desc">${esc(desc)}</div></div>`).join("");

    $("#modelStats").innerHTML = [
      ["Catalog", `${state.model.catalogSize} titles`],
      ["TF‑IDF vocab", num(state.model.tfidf.vocabulary)],
      ["Ratings indexed", num(state.model.totalRatings)],
      ["Train RMSE", f.trainRmse.toFixed(4)],
      ["Test RMSE", f.testRmse.toFixed(4)],
      ["Bias-only RMSE", f.biasOnlyRmse.toFixed(4)],
      ["Latent gain", `${f.improvementPct}% better`],
      ["Factors / epochs", `${f.factors} / ${f.epochs}`],
    ].map(([k, v]) => `<div class="stat"><div class="k">${esc(k)}</div><div class="v small-v">${esc(v)}</div></div>`).join("");

    const recs = state.sim[id] || [];
    const head = `<div class="compare-head"><span>Model score for each neighbour</span><span>0 → 1</span></div>`;
    $("#compareTable").innerHTML = head + recs.slice(0, 8).map((r) => `
      <div class="compare-item">
        <div class="top"><span>${esc(state.byId[r.id]?.title || r.id)}</span><span>${r.matchPct}%</span></div>
        <div class="bar-row"><span class="label">cosine</span><span class="track"><i style="width:${Math.round(r.storyScore * 100)}%"></i></span><span class="value">${r.storyScore.toFixed(2)}</span></div>
        <div class="bar-row"><span class="label">latent</span><span class="track blue"><i style="width:${Math.round(r.latentScore * 100)}%"></i></span><span class="value">${r.latentScore.toFixed(2)}</span></div>
        <div class="bar-row"><span class="label">blend</span><span class="track mix"><i style="width:${Math.round(r.blend * 100)}%"></i></span><span class="value">${r.blend.toFixed(2)}</span></div>
      </div>`).join("");

    renderHistogram();
    renderLatent(m);
  }

  function renderHistogram() {
    const movie = state.byId[state.labId || state.seedId] || state.movies[0];
    const buckets = state.histScope === "global" ? state.model.globalDistribution : movie.ratingDistribution;
    const max = Math.max(...buckets, 1);
    const total = buckets.reduce((a, b) => a + b, 0);
    const mean = buckets.reduce((a, n, i) => a + n * (i + 1), 0) / total;
    $("#histogram").innerHTML = buckets.map((n, i) => `
      <div class="hist-col" title="${i + 1}★ · ${num(n)} ratings">
        <div class="hist-bar" style="height:${Math.max(2, n / max * 100)}%"></div>
        <span class="hist-label">${i + 1}</span>
      </div>`).join("");
    $("#histCaption").textContent = state.histScope === "global"
      ? `${num(total)} ratings across ${state.model.catalogSize} titles · mean ${mean.toFixed(2)}/10`
      : `${num(total)} ratings for ${movie.title} · mean ${(movie.rating).toFixed(2)}/10 · deterministic demo distribution`;
  }

  function renderLatent(m) {
    const vec = m.latent || [];
    const max = Math.max(...vec.map(Math.abs), 0.01);
    $("#latentBars").innerHTML = vec.map((v, i) => `
      <div class="latent-col ${v >= 0 ? "pos" : "neg"}" title="dim ${i + 1}: ${v >= 0 ? "+" : ""}${v.toFixed(3)}">
        <i style="height:${Math.max(2, Math.abs(v) / max * 100)}%"></i>
      </div>`).join("");
  }

  /* ---------------------------------------------------------- curator */
  function findMentioned(text) {
    const q = ` ${norm(text)} `;
    let best = null;
    for (const m of state.movies) {
      const t = ` ${norm(m.title)} `;
      if (q.includes(t) && (!best || m.title.length > best.title.length)) best = m;
    }
    if (best) return best;
    const words = q.split(" ").filter(Boolean);
    for (const m of state.movies) {
      const parts = norm(m.title).split(" ").filter((w) => w.length > 3);
      if (parts.length > 1 && parts.every((w) => words.includes(w))) return m;
    }
    return null;
  }

  function curatorAnswer(text) {
    const q = norm(text);
    const words = new Set(q.split(" "));
    const title = findMentioned(text);
    const mood = state.model.moodList.find((x) => words.has(norm(x)));
    const similar = ["similar", "like", "alike", "next", "more", "after"].some((w) => words.has(w));
    const about = ["what", "about", "story", "plot", "premise", "summary"].some((w) => words.has(w));

    if (title && similar) {
      const recs = (state.sim[title.id] || []).slice(0, 4);
      return `If you loved ${title.title}, queue these next:\n\n` + recs.map((r, i) =>
        `${i + 1}. ${state.byId[r.id].title} (${state.byId[r.id].year}) — ${r.matchPct}% match, ${r.reasons[0] || "strong story overlap"}`).join("\n");
    }
    if (title) {
      if (words.has("director") || words.has("directed")) return `${title.title} (${title.year}) was directed by ${title.director}, starring ${title.cast.join(", ")}.`;
      if (words.has("cast") || words.has("stars") || words.has("starring")) return `${title.title} stars ${title.cast.join(", ")}.`;
      if (words.has("runtime") || words.has("long") || words.has("minutes")) return `${title.title} runs about ${title.runtime} ${title.type === "series" ? "minutes per episode" : "minutes"}.`;
      if (words.has("rating") || words.has("rated") || words.has("score")) return `${title.title} is rated ${title.rating.toFixed(1)}/10 across ${num(title.ratingCount)} ratings. ${title.plot}`;
      if (words.has("genre") || words.has("mood") || words.has("vibe")) return `${title.title} is ${title.genres.join(", ")} with ${title.mood.join(", ").toLowerCase()} energy — ${title.tone.join(", ")}.`;
      return `${title.title} (${title.year}) — ${title.genres.join(", ")}, ${title.type}, ${title.rating.toFixed(1)}/10.\n\n${title.plot}`;
    }
    if (mood && ["something", "anything", "movie", "movies", "series", "show", "watch", "tonight", "night", "weekend", "mood", "vibe"].some((w) => words.has(w))) {
      return `For a ${mood.toLowerCase()} night, I'd go with:\n\n` + moodRank(mood).slice(0, 4).map((p, i) =>
        `${i + 1}. ${p.m.title} (${p.m.year}) — ${p.m.genres[0]}, ${p.m.rating.toFixed(1)}/10, ${p.pct}% mood fit`).join("\n");
    }
    const genre = Object.keys(state.model.genres).find((g) => words.has(norm(g)));
    if (genre && ["best", "top", "great", "good", "recommend"].some((w) => words.has(w))) {
      const top = state.movies.filter((m) => m.genres.includes(genre)).sort((a, b) => b.rating - a.rating).slice(0, 4);
      return `The strongest ${genre} titles in the index:\n\n` + top.map((m, i) =>
        `${i + 1}. ${m.title} (${m.year}) — ${m.rating.toFixed(1)}/10, ${m.mood.slice(0, 2).join(" + ").toLowerCase()}`).join("\n");
    }
    if (words.has("together") || words.has("friend") || words.has("couple")) {
      return "Tell me two films you each love — for example “mix Interstellar and The Office” — then open My Taste and use Watch Together. I score every title against both neighbourhoods.";
    }
    if (["hi", "hello", "hey", "yo"].some((w) => words.has(w))) {
      return `Hey! I'm the Cine AI curator. I know all ${state.movies.length} titles — ask me about a plot, what to watch next, or what fits your mood tonight.`;
    }
    if (words.has("help") || q.includes("who are you") || q.includes("what can you")) {
      return "Try:\n• What is Toy Story about?\n• Movies like Interstellar\n• Something for a dark night\n• Best Sci-Fi titles\n• Who directed Dune?";
    }
    if (["what", "which", "any"].some((w) => words.has(w)) && ["watch", "queue", "tonight", "weekend"].some((w) => words.has(w))) {
      return "Tonight I'd go with:\n\n" + [...state.movies].sort((a, b) => b.rating - a.rating).slice(0, 3).map((m, i) =>
        `${i + 1}. ${m.title} (${m.year}) — ${m.rating.toFixed(1)}/10, ${m.mood.slice(0, 2).join(" + ").toLowerCase()}`).join("\n") + "\n\nName a movie you loved and I'll find close story matches.";
    }
    if (!title && about) logNoMatch(text);
    return `I'm a catalog-grounded curator — I answer from the ${state.movies.length} indexed titles, with no API key and no network call.\n\nAsk “What is Severance about?”, “Movies like Inception”, or “Best mind-bending series”.`;
  }

  function pushMsg(role, text) {
    const el = document.createElement("div");
    el.className = `msg ${role}`;
    el.textContent = text;
    $("#chatLog").appendChild(el);
    $("#chatLog").scrollTop = $("#chatLog").scrollHeight;
  }

  function sendChat(text) {
    const q = String(text || "").trim();
    if (!q) return;
    pushMsg("user", q);
    pushMsg("bot", curatorAnswer(q));
  }

  /* ---------------------------------------------------------- wiring */
  function bind() {
    $$(".tab").forEach((t) => t.onclick = () => showTab(t.dataset.tab));
    window.addEventListener("hashchange", () => {
      const name = location.hash.slice(1);
      if ($(`#view-${name}`)) showTab(name);
    });

    $("#seedGo").onclick = () => findSimilar($("#seedInput").value.trim());
    const seed = $("#seedInput");
    seed.addEventListener("input", () => renderTypeahead(seed.value));
    seed.addEventListener("keydown", (e) => {
      const box = $("#typeahead");
      const items = $$("button", box);
      if (e.key === "ArrowDown" && items.length) {
        e.preventDefault();
        state.taIndex = (state.taIndex + 1) % items.length;
        items.forEach((b, i) => b.classList.toggle("sel", i === state.taIndex));
      } else if (e.key === "ArrowUp" && items.length) {
        e.preventDefault();
        state.taIndex = (state.taIndex - 1 + items.length) % items.length;
        items.forEach((b, i) => b.classList.toggle("sel", i === state.taIndex));
      } else if (e.key === "Enter") {
        const chosen = items[state.taIndex];
        if (!box.hidden && chosen) {
          findSimilar(state.byId[chosen.dataset.id].title);
          seed.value = state.byId[chosen.dataset.id].title;
          box.hidden = true;
        } else findSimilar(seed.value.trim());
      } else if (e.key === "Escape") {
        box.hidden = true;
      }
    });
    $("#typeahead").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-id]");
      if (!b) return;
      const m = state.byId[b.dataset.id];
      seed.value = m.title;
      $("#typeahead").hidden = true;
      findSimilar(m.title);
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-box")) $("#typeahead").hidden = true;
    });
    $$(".example").forEach((b) => b.onclick = () => { seed.value = b.dataset.title; findSimilar(b.dataset.title); });

    document.addEventListener("click", (e) => {
      const like = e.target.closest("[data-like]");
      if (like) { e.stopPropagation(); toggleLike(like.dataset.like); return; }
      const card = e.target.closest(".card[data-id]");
      if (card) { setSeed(card.dataset.id); showTab("discover"); }
    });
    document.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("card")) {
        e.preventDefault();
        setSeed(e.target.dataset.id);
        showTab("discover");
      }
    });

    ["dirSearch", "dirGenre", "dirType", "dirMood", "dirSort"].forEach((id) => {
      const el = $(`#${id}`);
      const handler = id === "dirSearch" ? "input" : "change";
      el.addEventListener(handler, () => { state.dirLimit = 48; renderDirectory(); });
    });
    $("#dirMore").onclick = () => { state.dirLimit += 48; renderDirectory(); };

    $("#clearLiked").onclick = () => { state.liked = []; save(LS_LIKED, []); renderTaste(); };
    $("#pairGo").onclick = renderPair;
    [$("#pairA"), $("#pairB")].forEach((el) => el.addEventListener("change", renderPair));

    $("#labSeed").onchange = (e) => { state.labId = e.target.value; renderLab(); };
    $$(".seg-btn").forEach((b) => b.onclick = () => {
      state.histScope = b.dataset.dist;
      $$(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderHistogram();
    });

    $("#chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChat($("#chatInput").value);
      $("#chatInput").value = "";
    });
    $$("#chatSuggestions button").forEach((b) => b.onclick = () => { showTab("curator"); sendChat(b.textContent); });
  }

  /* ---------------------------------------------------------- init */
  async function init() {
    try {
      await loadData();
    } catch (err) {
      $("#hero").innerHTML = `<div class="empty">Could not load the precomputed artifacts. Serve this folder over HTTP (for example <span class="mono">python -m http.server</span>) — <span class="mono">file://</span> cannot fetch JSON.</div>`;
      console.error("Cine AI data load failed:", err);
      return;
    }
    state.liked = store(LS_LIKED, []).filter((id) => state.byId[id]);
    $("#catalogCount").textContent = state.movies.length;

    const genres = [...new Set(state.movies.flatMap((m) => m.genres))].sort();
    $("#dirGenre").innerHTML += genres.map((g) => `<option>${esc(g)}</option>`).join("");
    $("#dirMood").innerHTML += state.model.moodList.map((m) => `<option>${esc(m)}</option>`).join("");
    $("#labSeed").innerHTML = state.movies.map((m) => `<option value="${esc(m.id)}">${esc(m.title)} (${m.year})</option>`).join("");

    $("#dirStats").innerHTML = [
      ["Titles", state.model.catalogSize], ["Films", state.model.movies], ["Series", state.model.series],
      ["Genres", Object.keys(state.model.genres).length], ["Sim pairs", num(state.model.catalogSize * state.model.topK)],
      ["Simulated ratings", num(state.model.totalRatings)],
    ].map(([k, v]) => `<div class="stat"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");

    bind();
    populatePairs();
    renderDirectory();
    renderMood();
    renderTaste();
    setSeed("toy-story", false);
    const hash = location.hash.slice(1);
    if (hash && $(`#view-${hash}`)) showTab(hash);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
