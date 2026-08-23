/* ===========================================================================
   Market Making Simulator — front-end controller

   Ported from the designer's `frontend/MM Simulator.dc.html`. That file shipped
   with a JavaScript stand-in engine so the design could be previewed on its own;
   the designer marked it "in the real build this is data/returns.parquet". This
   file keeps the design's rendering — SVG paths computed here, no charting
   library — and replaces the stand-in with calls to the real API.

   No framework, no build step, no CDN. All numerical work is server-side, which
   is what keeps a seeded run reproducible: the replay cannot perturb the numbers.
   =========================================================================== */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  /* Every control's DOM id equals its SimConfig field name, so read and write
     are both a loop and adding a parameter is a three-line change. */
  const FIELDS = [
    "S0", "K", "T", "path_model", "mu", "sigma", "lam", "jump_mean", "jump_std",
    "security", "start_date", "block_len", "r", "q", "pricing_sigma",
    "half_spread", "quote_size", "fill_intensity", "flow_skew",
    "hedge_steps", "n_steps", "horizon", "seed",
  ];
  /* Chosen with buttons rather than inputs, so they live outside FIELDS. */
  const SEGMENTED = ["option_type", "vol_mode", "pricing_model"];

  /* The designer's five presets, verbatim. They deliberately do NOT set
     flow_skew — see the note rendered under the Flow skew control. */
  const PRESETS = {
    matched:     { pricing_model: "black_scholes", path_model: "gbm", half_spread: 0.15, lam: 1, jump_mean: -0.05, jump_std: 0.1 },
    steamroller: { pricing_model: "black_scholes", path_model: "merton", lam: 4, jump_mean: -0.12, jump_std: 0.18, half_spread: 0.15 },
    right_model: { pricing_model: "merton", path_model: "merton", lam: 4, jump_mean: -0.12, jump_std: 0.18, half_spread: 0.15 },
    real_world:  { pricing_model: "black_scholes", path_model: "historical_bootstrap", security: "NVDA", block_len: 20, vol_mode: "actual" },
    squeeze:     { pricing_model: "black_scholes", path_model: "historical_replay", security: "GME", start_date: "2020-11-02", n_steps: 250 },
  };

  const C = {
    ink: "#141d2e", ink2: "#3f4d63", ink5: "#7c8ba0",
    model: "#5e6a79", accent: "#2563c9", truth: "#0b3a7a", loss: "#c2413c", warn: "#a9711c",
  };

  const state = { res: null, meta: null, cfg: null, i: 0, dist: null, tab: "sim" };
  let timer = null;
  let debounce = null;
  let securities = {};

  /* ---------------- formatting ---------------- */

  const fmt = (v, d = 2) => (v == null || !isFinite(v) ? "—" : Number(v).toFixed(d));
  const sgn = (v, d = 2) =>
    v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "−") + Math.abs(Number(v)).toFixed(d);
  const pct = (v, d = 1) =>
    v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "−") + (Math.abs(Number(v)) * 100).toFixed(d) + "%";

  /* ---------------- SVG geometry (the designer's chart math) ---------------- */

  const W = 1000, H = 320, PAD = 14;

  function pathFor(ys, count, lo, hi) {
    if (!ys || count < 2) return "";
    const span = hi - lo || 1;
    const inner = H - 2 * PAD;
    const n = ys.length - 1;
    let s = "";
    for (let i = 0; i < count; i++) {
      const x = (i / n) * W;
      const y = PAD + inner * (1 - (ys[i] - lo) / span);
      s += (i === 0 ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2);
    }
    return s;
  }

  /** Trace `upper` forward then `lower` back, to fill the region between them. */
  function bandFor(upper, lower, count, lo, hi) {
    if (count < 2) return "";
    const span = hi - lo || 1;
    const inner = H - 2 * PAD;
    const n = upper.length - 1;
    let down = "";
    for (let k = count - 1; k >= 0; k--) {
      const x = (k / n) * W;
      const y = PAD + inner * (1 - (lower[k] - lo) / span);
      down += "L" + x.toFixed(2) + " " + y.toFixed(2);
    }
    return pathFor(upper, count, lo, hi) + down + "Z";
  }

  function rangeOf(arrays) {
    let lo = Infinity, hi = -Infinity;
    for (const a of arrays) for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) hi = lo + 1;
    const pad = 0.08 * (hi - lo);
    return [lo - pad, hi + pad];
  }

  const axisLabels = (lo, hi, f) => [3, 2, 1, 0].map((k) => f(lo + (hi - lo) * (k + 0.5) / 4));

  function setAxis(el, values) {
    [...el.children].forEach((span, i) => { span.textContent = values[i] ?? ""; });
  }

  /* ---------------- config plumbing ---------------- */

  async function boot() {
    const [defaults, secs] = await Promise.all([
      fetch("/api/defaults").then((r) => r.json()),
      fetch("/api/securities").then((r) => r.json()),
    ]);
    securities = secs;

    const sel = $("security");
    Object.keys(secs).sort().forEach((sym) => {
      const o = document.createElement("option");
      o.value = sym;
      o.textContent = `${sym} · ${(secs[sym].ann_vol * 100).toFixed(0)}% vol`;
      sel.appendChild(o);
    });

    FIELDS.forEach((f) => {
      const el = $(f);
      if (!el) return;
      const v = defaults[f];
      el.value = v === null || v === undefined ? "" : v;
    });
    SEGMENTED.forEach((g) => setSegment(g, defaults[g]));

    // Sensible starting points for controls the defaults leave blank.
    if (!$("security").value) $("security").value = "NVDA";
    if (!$("start_date").value) $("start_date").value = "2020-11-02";
    $("hedge_steps").value = 24; // the designer's default; replays faster than 30

    syncSliders();
    syncMode();
    run();
  }

  function readConfig() {
    const cfg = {};
    FIELDS.forEach((f) => {
      const el = $(f);
      if (!el) return;
      // "" -> null: Pydantic Optionals accept null but reject empty strings.
      cfg[f] = el.value === "" ? null : el.value;
    });
    SEGMENTED.forEach((g) => { cfg[g] = activeSegment(g); });

    // Never let a stale ticker ride along into a synthetic run.
    const mode = $("path_model").value;
    if (!mode.startsWith("historical")) { cfg.security = null; cfg.start_date = null; }
    if (mode !== "historical_replay") cfg.start_date = null;
    return cfg;
  }

  /* ---------------- segmented controls ---------------- */

  const segGroup = (name) => document.querySelector(`.segs[data-group="${name}"]`);

  function activeSegment(name) {
    const on = segGroup(name).querySelector(".seg.on");
    return on ? on.dataset.val : null;
  }
  function setSegment(name, value) {
    segGroup(name).querySelectorAll(".seg").forEach((b) =>
      b.classList.toggle("on", b.dataset.val === value));
  }

  function syncSliders() {
    document.querySelectorAll('input[type="range"][data-for]').forEach((r) => {
      const target = $(r.dataset.for);
      if (target && target.value !== "") r.value = target.value;
    });
  }

  /* ---------------- mode-dependent UI ---------------- */

  function syncMode() {
    const mode = $("path_model").value;
    document.querySelectorAll("[data-modes]").forEach((el) => {
      el.hidden = !el.dataset.modes.split(/\s+/).includes(mode);
    });

    // Empirical data is daily, so horizon is derived from n_steps. Lock it.
    const empirical = mode.startsWith("historical");
    const horizon = $("horizon");
    horizon.readOnly = empirical;
    if (empirical) horizon.value = (Number($("n_steps").value || 0) / 252).toFixed(4);

    updateBeliefBar();
    updateDerivedNotes();
    updateSecurityMeta();
  }

  function updateBeliefBar() {
    const pm = activeSegment("pricing_model");
    const path = $("path_model").value;
    const empirical = path.startsWith("historical");

    $("beliefLabel").textContent = pm === "merton" ? "MERTON" : "BLACK–SCHOLES";
    $("truthLabel").textContent = empirical
      ? `${$("security").value} · ${path === "historical_replay" ? "REPLAY" : "BOOTSTRAP"}`
      : path === "merton" ? "MERTON" : "GBM";

    const badge = $("matchHint");
    if (empirical) {
      badge.textContent = "MODEL vs REALITY";
      badge.style.color = C.warn;
    } else if ((path === "merton") === (pm === "merton")) {
      badge.textContent = "MATCHED";
      badge.style.color = C.accent;
    } else {
      badge.textContent = "MISMATCHED";
      badge.style.color = C.loss;
    }
  }

  function updateDerivedNotes() {
    const T = Number($("T").value) || 0;
    $("tDays").textContent = `${Math.round(T * 252)} trading days`;

    const mj = Number($("jump_mean").value) || 0;
    const sj = Number($("jump_std").value) || 0;
    $("jumpK").textContent =
      `mean jump size k = ${sgn(Math.exp(mj + 0.5 * sj * sj) - 1, 4)} · compensated drift`;

    const base = (Number($("fill_intensity").value) || 0) * (Number($("quote_size").value) || 0);
    const skew = Number($("flow_skew").value) || 0;
    const pLift = Math.min(Math.max(base * (1 + skew), 0), 0.98);
    const pHit = Math.min(Math.max(base * (1 - skew), 0), 0.98);
    const n = Number($("n_steps").value) || 0;
    $("fillNote").textContent =
      `p(lift) = ${fmt(pLift, 3)} · p(hit) = ${fmt(pHit, 3)} · expected fills ${Math.round((pLift + pHit) * n)}`;

    const skewNote = $("skewNote");
    if (Math.abs(skew) < 0.01) {
      skewNote.textContent =
        "flow balanced — a level mispricing cancels here: the desk loses on what it sells too " +
        "cheap and gains the same on what it buys, so model risk shows only as variance. " +
        "Raise this to make it bite.";
      skewNote.style.color = C.warn;
    } else {
      skewNote.textContent = skew > 0
        ? "clients favour lifting the ask — the desk carries the side a mispricing punishes"
        : "clients favour hitting the bid — the desk is long the mispricing";
      skewNote.style.color = "";
    }

    const seeded = $("seed").value !== "";
    const replay = $("path_model").value === "historical_replay";
    $("seedNote").textContent = !seeded
      ? "no seed · every run draws a fresh path"
      : replay
        ? "replay ignores the seed for the PATH — the same window always gives the same prices; the seed still drives fills"
        : "seeded · the spine is drawn before any fills, so changing hedge steps or spread shows you the same market";
  }

  function updateSecurityMeta() {
    const rec = securities[$("security").value];
    if (!rec) { $("secRange").textContent = "—"; $("secStats").textContent = "—"; return; }
    $("secRange").textContent = `${rec.start} → ${rec.end}`;
    $("secStats").textContent =
      `vol ${fmt(rec.ann_vol, 2)} · skew ${fmt(rec.daily_skew, 2)} · kurt ${fmt(rec.daily_excess_kurtosis, 1)}`;
    $("empNote").textContent = rec.role
      ? `${rec.role.toLowerCase()} · ${rec.n_days.toLocaleString()} daily observations`
      : "";
  }

  /* ---------------- running ---------------- */

  function setStatus(text, color) {
    $("statusText").textContent = text;
    $("statusDot").style.background = color;
  }

  function stopAnim() { if (timer) { clearInterval(timer); timer = null; } }

  async function run() {
    stopAnim();
    setStatus("COMPUTING", C.warn);
    $("runBtn").disabled = true;
    try {
      const resp = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readConfig()),
      });
      const body = await resp.json();
      if (!resp.ok) throw new Error(describeError(body, resp.status));

      state.res = body.result;
      state.meta = body.meta;
      state.cfg = body.config;

      // Reflect anything the server overwrote (horizon in empirical modes).
      $("horizon").value = Number(body.config.horizon).toFixed(4);
      $("engineName").textContent = String(body.meta.engine).toUpperCase();
      $("runtimeMs").textContent = fmt(body.meta.runtime_ms, 0) + " ms";
      $("truthSource").textContent = String(body.meta.truth_source).toUpperCase();

      renderStatic();
      animate();
    } catch (err) {
      setStatus("ERROR", C.loss);
      $("verdictTitle").textContent = "REQUEST REJECTED";
      $("verdictTitle").style.color = C.loss;
      $("verdictDot").style.background = C.loss;
      $("verdictBody").textContent = err.message;
    } finally {
      $("runBtn").disabled = false;
    }
  }

  function describeError(body, status) {
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d) => `${d.loc[d.loc.length - 1]}: ${d.msg}`).join(" · ");
    }
    return `Request failed (${status})`;
  }

  function animate() {
    const n = state.res.t.length;
    const speed = Math.max(1, parseInt($("speed").value || "14", 10));
    setStatus("LIVE", C.accent);
    state.i = 0;
    renderFrame();
    stopAnim();
    timer = setInterval(() => {
      if (state.i >= n - 1) { stopAnim(); setStatus("DONE", C.truth); return; }
      state.i++;
      renderFrame();
    }, speed);
  }

  /* ---------------- render: once per run ---------------- */

  function renderStatic() {
    const s = state.res.summary;
    $("horizonLabel").textContent = fmt(state.cfg.horizon, 2);
    $("halfSpreadBig").textContent = fmt(s.half_spread, 2);
    $("gapValue").textContent = sgn(s.avg_mispricing, 3);
    $("gapValue").style.color = mispriceColor(s.avg_mispricing);
    renderSummary(s);
    renderVerdict(s);
  }

  const mispriceColor = (v) =>
    Math.abs(v) > 0.02 ? (v < 0 ? C.loss : C.warn) : C.ink2;

  function renderSummary(s) {
    const empirical = String(state.cfg.path_model).startsWith("historical");
    const rows = [
      ["Realized P/L", sgn(s.final_realized_pnl, 2), s.final_realized_pnl >= 0 ? C.accent : C.loss],
      ["Mispricing / contract", sgn(s.avg_mispricing, 3), mispriceColor(s.avg_mispricing)],
      ["Cum. edge gap · flow-dep.", sgn(s.model_vs_truth_gap, 2), C.ink2],
      ["Realized − truth gap", sgn(s.realized_vs_truth_gap, 2), C.ink2],
      ["Contracts traded",
        `${fmt(s.total_contracts_traded, 0)} (${fmt(s.contracts_bought, 0)}B / ${fmt(s.contracts_sold, 0)}S)`, C.ink],
      ["P/L step vol", fmt(s.pnl_step_vol, 3), s.pnl_step_vol > 0.6 ? C.warn : C.ink],
      ["Max drawdown", "$" + fmt(s.max_drawdown, 2), s.max_drawdown > 5 ? C.loss : C.ink],
      ["Truth grid stderr", empirical ? "±" + fmt(s.truth_grid_stderr, 4) : "n/a · closed form", C.ink2],
      ["Fallback-hedged fills", String(s.fallback_hedged_lives),
        s.fallback_hedged_lives > 0 ? C.warn : C.ink2],
      ["Grid out-of-range ticks", String(s.truth_out_of_range_ticks),
        s.truth_out_of_range_ticks > 0 ? C.warn : C.ink2],
      ["Effective horizon", fmt(state.cfg.horizon, 4) + " yr", C.ink2],
    ];
    $("summaryRows").innerHTML = rows.map(([k, v, color]) =>
      `<div class="sumrow"><span class="k">${k}</span><span class="v" style="color:${color}">${v}</span></div>`
    ).join("");
  }

  function renderVerdict(s) {
    const cfg = state.cfg;
    const empirical = String(cfg.path_model).startsWith("historical");
    const balanced = Math.abs(Number(cfg.flow_skew) || 0) < 0.01;
    const edge = s.avg_realized_edge;
    const model = cfg.pricing_model === "merton" ? "Merton" : "Black–Scholes";

    let title, body, color;
    if (empirical) {
      title = "MODEL vs REALITY";
      color = C.warn;
      body =
        `The desk prices ${model} into ${cfg.security}'s actual return-generating process ` +
        `(${cfg.vol_mode === "rescale" ? "shape only, vol rescaled to σ" : "the security's own realized vol"}). ` +
        `No closed-form model reproduces it, so the truth is itself a Monte Carlo estimate — read edge · truth ` +
        `together with its band. Mispriced by ${sgn(s.avg_mispricing, 3)}/contract; realized ` +
        `${sgn(edge, 3)} against ${fmt(s.half_spread, 3)} quoted.`;
    } else if (s.models_match) {
      title = "MODELS MATCHED";
      color = C.accent;
      body =
        `Pricing and reality agree, so there is no mispricing to be exposed to. Average realized edge ` +
        `${sgn(edge, 3)}/contract against the ${fmt(s.half_spread, 3)} half-spread quoted, with step-vol ` +
        `${fmt(s.pnl_step_vol, 3)} and a $${fmt(s.max_drawdown, 2)} drawdown. Buying below fair and ` +
        `selling above it earns the spread whichever way the underlying goes.`;
    } else if (balanced) {
      title = "MISPRICED · FLOW BALANCED";
      color = C.warn;
      body =
        `The model is wrong by ${sgn(s.avg_mispricing, 3)}/contract, but flow is balanced so it cancels: ` +
        `the desk loses on what it sells too cheap and gains the same on what it buys. Realized ` +
        `${sgn(edge, 3)}/contract — no systematic loss. The damage is all variance: step-vol ` +
        `${fmt(s.pnl_step_vol, 3)}, drawdown $${fmt(s.max_drawdown, 2)}. Raise flow skew to put the desk ` +
        `on the side a mispricing actually punishes.`;
    } else if (edge < s.half_spread * 0.5) {
      title = "STEAMROLLER";
      color = C.loss;
      body =
        `The desk believes it banked ${sgn(s.final_edge_model, 2)} of spread and realized ` +
        `${sgn(s.final_realized_pnl, 2)} — ${sgn(edge, 3)}/contract against ${fmt(s.half_spread, 3)} quoted. ` +
        `With one-sided flow the ${sgn(s.avg_mispricing, 3)}/contract mispricing no longer cancels, and the ` +
        `delta hedge cannot contain moves the model calls impossible. Step-vol ${fmt(s.pnl_step_vol, 3)}, ` +
        `drawdown $${fmt(s.max_drawdown, 2)}.`;
    } else {
      title = "MISPRICED · RAN LUCKY";
      color = C.warn;
      body =
        `The model is wrong by ${sgn(s.avg_mispricing, 3)}/contract, yet this run landed at ` +
        `${sgn(edge, 3)}/contract. Single runs in a jumpy world are dominated by variance — step-vol ` +
        `${fmt(s.pnl_step_vol, 3)}, drawdown $${fmt(s.max_drawdown, 2)}. Sweep the seed before concluding ` +
        `anything about expectancy.`;
    }

    $("verdictTitle").textContent = title;
    $("verdictTitle").style.color = color;
    $("verdictDot").style.background = color;
    $("verdictBody").textContent = body;
  }

  /* ---------------- render: per tick ---------------- */

  function renderFrame() {
    const res = state.res;
    if (!res) return;
    const n = res.t.length - 1;
    const count = Math.min(state.i + 1, n + 1);
    const idx = Math.max(0, count - 1);
    const s = res.summary;

    // Price chart: spot on the left scale, option quotes on the right. On one
    // scale the spread band would be an invisible hairline.
    const [sLo, sHi] = rangeOf([res.S]);
    const [qLo, qHi] = rangeOf([res.bid, res.ask]);
    $("spotPath").setAttribute("d", pathFor(res.S, count, sLo, sHi));
    $("bidPath").setAttribute("d", pathFor(res.bid, count, qLo, qHi));
    $("askPath").setAttribute("d", pathFor(res.ask, count, qLo, qHi));
    $("modelPath").setAttribute("d", pathFor(res.model_price, count, qLo, qHi));
    $("bandPath").setAttribute("d", bandFor(res.ask, res.bid, count, qLo, qHi));
    setAxis($("spotAxis"), axisLabels(sLo, sHi, (v) => fmt(v, 1)));
    setAxis($("quoteAxis"), axisLabels(qLo, qHi, (v) => fmt(v, 2)));

    // P/L chart: three curves on one scale.
    const [pLo, pHi] = rangeOf([res.realized_pnl, res.edge_model, res.edge_truth]);
    $("realizedPath").setAttribute("d", pathFor(res.realized_pnl, count, pLo, pHi));
    $("edgeModelPath").setAttribute("d", pathFor(res.edge_model, count, pLo, pHi));
    $("edgeTruthPath").setAttribute("d", pathFor(res.edge_truth, count, pLo, pHi));

    const inner = H - 2 * PAD;
    const zeroY = (PAD + inner * (1 - (0 - pLo) / (pHi - pLo))).toFixed(2);
    $("zeroLine").setAttribute("y1", zeroY);
    $("zeroLine").setAttribute("y2", zeroY);

    // Under empirical dynamics the truth is ESTIMATED, so draw its uncertainty.
    // Per-unit-strike stderr scales with the contract count the edge sums over.
    if (s.truth_grid_stderr > 0 && count > 1) {
      const band = 1.96 * s.truth_grid_stderr * Math.max(1, res.contracts[idx]);
      const up = res.edge_truth.map((v) => v + band);
      const dn = res.edge_truth.map((v) => v - band);
      $("truthBandPath").setAttribute("d", bandFor(up, dn, count, pLo, pHi));
    } else {
      $("truthBandPath").setAttribute("d", "");
    }
    setAxis($("pnlAxis"), axisLabels(pLo, pHi, (v) => sgn(v, 1)));

    const cursorX = count > 1 ? ((count - 1) / n) * W : 0;
    ["priceCursor", "pnlCursor"].forEach((id) => {
      $(id).setAttribute("x1", cursorX);
      $(id).setAttribute("x2", cursorX);
    });

    const cells = [
      ["TICK", `${idx} / ${n}`, C.ink],
      ["SPOT", fmt(res.S[idx], 2), C.truth],
      ["MODEL FV", fmt(res.model_price[idx], 3), C.model],
      ["CONTRACTS", fmt(res.contracts[idx], 0), C.ink],
      ["AVG EDGE", sgn(res.avg_edge[idx], 4), res.avg_edge[idx] >= 0 ? C.accent : C.loss],
      ["REALIZED", sgn(res.realized_pnl[idx], 2), res.realized_pnl[idx] >= 0 ? C.accent : C.loss],
      ["EDGE · MODEL", sgn(res.edge_model[idx], 2), C.model],
      ["EDGE · TRUTH", sgn(res.edge_truth[idx], 2), C.truth],
    ];
    $("statStrip").innerHTML = cells.map(([lbl, val, color]) =>
      `<div class="statcell"><span class="lbl">${lbl}</span><span class="val" style="color:${color}">${val}</span></div>`
    ).join("");

    $("tickLabel").textContent = `${idx} / ${n}`;
    $("avgEdgeBig").textContent = sgn(res.avg_edge[idx], 4);
    $("avgEdgeBig").style.color = res.avg_edge[idx] >= 0 ? C.accent : C.loss;

    renderBlotter(idx);
  }

  function renderBlotter(idx) {
    const fills = state.res.fills.filter((f) => f.i <= idx).slice(-11).reverse();
    if (!fills.length) {
      $("blotter").innerHTML = '<div class="empty">no fills yet</div>';
      return;
    }
    $("blotter").innerHTML = fills.map((f) =>
      `<div class="fill">` +
      `<span class="tick">${String(f.i).padStart(3, "0")}</span>` +
      `<span style="color:${f.side === "SELL" ? C.loss : C.accent}">${f.side}</span>` +
      `<span class="px">${fmt(f.px, 3)}</span>` +
      `<span style="color:${f.pnl >= 0 ? C.accent : C.loss}">${sgn(f.pnl, 3)}</span>` +
      `</div>`
    ).join("");
  }

  /* ---------------- distributions ---------------- */

  const DIST_STYLE = {
    gbm:       { name: "GBM",       stroke: "#0b3a7a", fill: "rgba(11,58,122,0.24)" },
    merton:    { name: "MERTON",    stroke: "#5e6a79", fill: "rgba(123,135,151,0.22)" },
    empirical: { name: "EMPIRICAL", stroke: "#2563c9", fill: "rgba(37,99,201,0.20)" },
  };

  async function runDistributions() {
    const btn = $("distRunBtn");
    btn.disabled = true;
    const prev = btn.textContent;
    btn.textContent = "SAMPLING…";
    try {
      const resp = await fetch("/api/distributions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config: readConfig(), n_paths: 15000 }),
      });
      const body = await resp.json();
      if (!resp.ok) throw new Error(describeError(body, resp.status));
      state.dist = body.result;
      renderDistributions();
    } catch (err) {
      $("distRows").innerHTML = `<div class="empty" style="color:${C.loss}">${err.message}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = prev;
    }
  }

  function renderDistributions() {
    const d = state.dist;
    const names = Object.keys(d.models);
    const nBins = d.edges.length - 1;
    const e0 = d.edges[0], e1 = d.edges[nBins];

    // The server ships bin edges and counts, not raw samples — 15k samples per
    // model would be megabytes of JSON to draw a few dozen bars.
    let peak = 0;
    names.forEach((k) => d.models[k].counts.forEach((c) => { if (c > peak) peak = c; }));
    peak = peak || 1;

    const HH = 400, barW = 1000 / nBins;
    const bars = [];
    names.forEach((k) => {
      const st = DIST_STYLE[k] || DIST_STYLE.gbm;
      d.models[k].counts.forEach((c, b) => {
        if (!c) return;
        const h = (c / peak) * (HH - 20);
        bars.push(
          `<rect x="${(b * barW).toFixed(2)}" y="${(HH - h).toFixed(2)}" ` +
          `width="${barW.toFixed(2)}" height="${h.toFixed(2)}" ` +
          `fill="${st.fill}" stroke="${st.stroke}" stroke-width="0.6"></rect>`
        );
      });
    });
    $("histBars").innerHTML = bars.join("");

    const zeroX = ((0 - e0) / (e1 - e0 || 1)) * 1000;
    $("zeroReturn").setAttribute("x1", zeroX);
    $("zeroReturn").setAttribute("x2", zeroX);

    $("histLo").textContent = pct(e0, 0);
    $("histHi").textContent = pct(e1, 0);
    $("histPathsLabel").textContent =
      `${d.n_paths.toLocaleString()} paths per model · ${nBins} shared bins`;

    const hasEmp = names.includes("empirical");
    $("empLegend").hidden = !hasEmp;
    if (hasEmp) $("empLegendName").textContent = String(d.security || "EMPIRICAL").toUpperCase();

    $("distRows").innerHTML = names.map((k) => {
      const st = DIST_STYLE[k] || DIST_STYLE.gbm;
      const m = d.models[k].stats;
      const label = k === "empirical" ? (d.security || "EMPIRICAL") : st.name;
      return `<div class="distrow">` +
        `<span style="color:${st.stroke}">${label}</span>` +
        `<span>${pct(m.mean, 2)}</span>` +
        `<span>${pct(m.std, 1)}</span>` +
        `<span>${fmt(m.skew, 2)}</span>` +
        `<span>${fmt(m.excess_kurtosis, 2)}</span>` +
        `<span style="color:${C.loss}">${pct(m.worst, 1)}</span>` +
        `<span>${pct(m.best, 1)}</span>` +
        `<span style="color:${C.warn}">${pct(m.var_1pct, 1)}</span>` +
        `</div>`;
    }).join("");
  }

  /* ---------------- tabs ---------------- */

  function switchTab(name) {
    state.tab = name;
    document.querySelectorAll(".tabbtn[data-tab]").forEach((t) =>
      t.classList.toggle("on", t.dataset.tab === name));
    $("tab-sim").hidden = name !== "sim";
    $("tab-dist").hidden = name !== "dist";
    if (name === "dist" && !state.dist) runDistributions();
  }

  /* ---------------- events ---------------- */

  function clearPresetHighlight() {
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("on"));
  }

  /** Re-run once the user stops fiddling, so dragging a slider stays smooth. */
  function scheduleRun() {
    clearTimeout(debounce);
    debounce = setTimeout(run, 260);
  }

  function onFieldChange() {
    syncSliders();
    syncMode();
    clearPresetHighlight();
    scheduleRun();
  }

  function applyPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;
    Object.entries(preset).forEach(([k, v]) => {
      if (SEGMENTED.includes(k)) setSegment(k, v);
      else if ($(k)) $(k).value = v;
    });
    document.querySelectorAll("[data-preset]").forEach((b) =>
      b.classList.toggle("on", b.dataset.preset === name));
    syncSliders();
    syncMode();
    clearTimeout(debounce);
    run();
  }

  document.addEventListener("DOMContentLoaded", () => {
    boot().catch((err) => {
      setStatus("ERROR", C.loss);
      $("verdictBody").textContent = "Could not reach the API: " + err.message;
    });

    $("runBtn").addEventListener("click", () => { clearTimeout(debounce); run(); });
    $("stopBtn").addEventListener("click", () => {
      stopAnim();
      if (state.res) { state.i = state.res.t.length - 1; renderFrame(); }
      setStatus("PAUSED", C.ink5);
    });
    $("distRunBtn").addEventListener("click", runDistributions);

    FIELDS.forEach((f) => {
      const el = $(f);
      if (el) el.addEventListener("change", onFieldChange);
    });

    // Sliders write through to their number input, then behave identically.
    document.querySelectorAll('input[type="range"][data-for]').forEach((r) => {
      r.addEventListener("input", () => {
        const target = $(r.dataset.for);
        if (!target) return;
        target.value = r.value;
        syncMode();
        clearPresetHighlight();
        scheduleRun();
      });
    });

    document.querySelectorAll(".segs").forEach((group) => {
      group.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg");
        if (!btn) return;
        setSegment(group.dataset.group, btn.dataset.val);
        syncMode();
        clearPresetHighlight();
        scheduleRun();
      });
    });

    document.querySelectorAll("[data-preset]").forEach((b) =>
      b.addEventListener("click", () => applyPreset(b.dataset.preset)));
    document.querySelectorAll(".tabbtn[data-tab]").forEach((t) =>
      t.addEventListener("click", () => switchTab(t.dataset.tab)));
  });
})();
