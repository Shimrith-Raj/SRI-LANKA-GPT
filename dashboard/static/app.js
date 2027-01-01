// V6 live trainer dashboard: vanilla JS, polls the local FastAPI server.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v === null || v === undefined ? "–" : `${v.toFixed(1)}%`);

const S = {
  run: null,          // run id being viewed
  rev: 0,             // last items revision fetched
  items: new Map(),   // key -> item
  trainNext: 0,
  logs: [],
  boundaries: [],
  models: { claude: [], antigravity: [] },
  sbStage: "",
  sbGroup: "by_set",
  state: null,
  srcKind: "remote",
  feedDirty: true,
  configLoaded: false,
};

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body || {}) });
const runQ = () => (S.run ? `run=${encodeURIComponent(S.run)}&` : "");

// ------------------------------------------------------------------ loss chart
const boundaryPlugin = {
  id: "stageBoundaries",
  afterDatasetsDraw(chart) {
    const { ctx, chartArea, scales } = chart;
    ctx.save();
    ctx.font = "11px Segoe UI, sans-serif";
    for (const b of S.boundaries) {
      const x = scales.x.getPixelForValue(b.gstep);
      if (x < chartArea.left - 1 || x > chartArea.right) continue;
      ctx.strokeStyle = "rgba(234,179,8,0.55)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(x, chartArea.top); ctx.lineTo(x, chartArea.bottom); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#eab308";
      ctx.fillText(b.stage.toUpperCase(), x + 4, chartArea.top + 12);
    }
    ctx.restore();
  },
};
let chart = null;
function initChart() {
  if (!window.Chart) { $("lossInfo").textContent = "(Chart.js could not load from the CDN)"; return; }
  Chart.defaults.color = "#98b0a3";
  Chart.defaults.borderColor = "rgba(255,255,255,0.06)";
  chart = new Chart($("lossChart"), {
    type: "line",
    data: { datasets: [
      { label: "train loss", data: [], borderColor: "#10b981", backgroundColor: "#10b981", borderWidth: 1.6, pointRadius: 0, tension: 0.2 },
      { label: "eval loss", data: [], borderColor: "#f472b6", backgroundColor: "#f472b6", borderWidth: 0, pointRadius: 3.5, showLine: false },
    ] },
    options: {
      animation: false, responsive: true, maintainAspectRatio: false, parsing: false,
      interaction: { mode: "nearest", intersect: false },
      scales: {
        x: { type: "linear", title: { display: true, text: "step (cumulative across stages)" } },
        y: { title: { display: true, text: "loss" } },
      },
      plugins: {
        legend: { labels: { boxWidth: 10 } },
        tooltip: { callbacks: { title: (ctx) => {
          const l = S.logs[ctx[0].raw.i];
          return l ? `${l.stage} step ${l.step}/${l.max_steps ?? "?"} · epoch ${l.epoch ?? "?"}` : "";
        } } },
      },
    },
    plugins: [boundaryPlugin],
  });
}
function updateChart() {
  if (!chart) return;
  chart.data.datasets[0].data = S.logs.map((l, i) => ({ x: l.gstep, y: l.loss, i })).filter((p) => p.y != null);
  chart.data.datasets[1].data = S.logs.map((l, i) => ({ x: l.gstep, y: l.eval_loss, i })).filter((p) => p.y != null);
  chart.update("none");
  const last = S.logs[S.logs.length - 1];
  $("lossInfo").textContent = last ? `${last.stage} step ${last.step}/${last.max_steps ?? "?"} · loss ${last.loss?.toFixed?.(4) ?? last.loss} · lr ${last.lr ?? "–"}` : "";
}

// ------------------------------------------------------------------ models / judge controls
function fillModelSelect(sel, provider, value) {
  const list = S.models[provider] || [];
  sel.innerHTML = list.map((m) => `<option value="${esc(m.id)}">${esc(m.name && m.name !== m.id ? `${m.id} — ${m.name}` : m.id)}</option>`).join("");
  if (value && !list.some((m) => m.id === value)) sel.insertAdjacentHTML("afterbegin", `<option value="${esc(value)}">${esc(value)}</option>`);
  if (value) sel.value = value;
}
async function loadModels(refresh = false) {
  S.models = refresh ? await post("/api/models/refresh") : await api("/api/models");
  if (S.state) applyJudgeConfig(S.state.judge, true);
}
function applyJudgeConfig(j, force = false) {
  if (S.configLoaded && !force) return;
  S.configLoaded = true;
  $("jProvider").value = j.provider;
  fillModelSelect($("jModel"), j.provider, j.model);
  $("jFbProvider").value = j.fallback_provider;
  fillModelSelect($("jFbModel"), j.fallback_provider, j.fallback_model);
  $("jBatch").value = j.batch_size;
  document.querySelectorAll("#jSets input").forEach((c) => (c.checked = j.sets.includes(c.value)));
}
async function sendJudgeConfig(extra = {}) {
  const sets = [...document.querySelectorAll("#jSets input")].filter((c) => c.checked).map((c) => c.value);
  await post("/api/judge/config", {
    provider: $("jProvider").value, model: $("jModel").value,
    fallback_provider: $("jFbProvider").value, fallback_model: $("jFbModel").value,
    batch_size: parseInt($("jBatch").value, 10) || 10, sets, ...extra,
  });
  poll();
}
$("jProvider").onchange = () => { fillModelSelect($("jModel"), $("jProvider").value, $("jProvider").value === "claude" ? "sonnet" : "gemini-helium-medium"); sendJudgeConfig(); };
$("jFbProvider").onchange = () => { fillModelSelect($("jFbModel"), $("jFbProvider").value, $("jFbProvider").value === "claude" ? "haiku" : "gemini-helium-medium"); sendJudgeConfig(); };
["jModel", "jFbModel", "jBatch"].forEach((id) => ($(id).onchange = () => sendJudgeConfig()));
document.querySelectorAll("#jSets input").forEach((c) => (c.onchange = () => sendJudgeConfig()));
$("jToggle").onclick = () => sendJudgeConfig({ enabled: !(S.state && S.state.judge.enabled) });
$("jOnce").onclick = async () => {
  $("jOnce").disabled = true;
  try { const r = await post("/api/judge/once", { n: parseInt($("jBatch").value, 10) || 10 }); if (r.note) alert(r.note); }
  catch (e) { alert(e.message); }
  finally { $("jOnce").disabled = false; poll(); }
};
$("jRetry").onclick = async () => { await post("/api/judge/retry_errors"); poll(); };
$("jPrimary").onclick = async () => { await post("/api/judge/use_primary"); poll(); };
$("jRefresh").onclick = async () => { $("jRefresh").disabled = true; try { await loadModels(true); } finally { $("jRefresh").disabled = false; } };
$("bannerClose").onclick = async () => { await post("/api/banner/dismiss"); poll(); };

// ------------------------------------------------------------------ source controls
document.querySelectorAll("#srcTabs .tab").forEach((b) => (b.onclick = () => setSrcTab(b.dataset.kind)));
function setSrcTab(kind) {
  S.srcKind = kind;
  document.querySelectorAll("#srcTabs .tab").forEach((b) => b.classList.toggle("active", b.dataset.kind === kind));
  document.querySelectorAll(".src-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.kind !== kind));
  if (kind === "replay") loadSaved();
}
async function loadSaved() {
  const runs = await api("/api/saved_runs");
  $("srcSaved").innerHTML = `<option value="">(pick a saved run)</option>` +
    runs.map((r) => `<option value="${esc(r.path)}">${esc(r.name)} · ${(r.bytes / 1024).toFixed(0)} KB · ${esc(r.modified)}</option>`).join("");
}
$("srcConnect").onclick = async () => {
  const k = S.srcKind;
  const body = { kind: k };
  if (k === "remote") { body.url = $("srcUrl").value.trim(); body.token = $("srcToken").value.trim(); }
  if (k === "file") body.path = $("srcPath").value.trim().replace(/^"|"$/g, "");
  if (k === "replay") { body.path = ($("srcSaved").value || $("srcReplayPath").value.trim()).replace(/^"|"$/g, ""); body.speed = parseFloat($("srcSpeed").value); }
  try { await post("/api/source", body); S.run = null; resetView(); poll(); } catch (e) { alert(e.message); }
};
$("srcStop").onclick = async () => { await post("/api/source/stop"); poll(); };
function applySourceConfig(sc) {
  $("srcUrl").value = sc.url || ""; $("srcToken").value = sc.token || "";
  $("srcPath").value = sc.path || ""; $("srcReplayPath").value = sc.replay_path || "";
  $("srcSpeed").value = String(sc.speed ?? 20);
  setSrcTab(sc.kind || "remote");
}

// ------------------------------------------------------------------ run selection
$("runSelect").onchange = () => { S.run = $("runSelect").value || null; S.userPickedRun = true; resetView(); poll(); };
function resetView() {
  S.rev = 0; S.items.clear(); S.trainNext = 0; S.logs = []; S.boundaries = []; S.sbStage = ""; S.feedDirty = true;
  updateChart();
}

// ------------------------------------------------------------------ header
function renderHeader(st) {
  const runs = st.runs || [];
  const sel = $("runSelect");
  const want = S.run || st.current || "";
  sel.innerHTML = runs.length ? runs.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("") : `<option value="">(no run yet)</option>`;
  sel.value = want;
  const run = st.run;
  $("hModel").textContent = run?.model_key || "–";
  $("hStage").textContent = run?.stage || "–";
  $("hStatus").textContent = run ? (run.status_message || run.status_stage || "running") : "waiting for events";
  $("hStatus").title = $("hStatus").textContent;
  const src = st.source;
  const dot = $("hSrcDot");
  dot.className = "dot " + ({ live: "live", replaying: "live", connecting: "warn", waiting: "warn", ended: "", idle: "" }[src.state] ?? "err");
  $("hSrc").textContent = src.kind ? `${src.kind}: ${src.state}` : "idle";
  $("srcInfo").innerHTML = src.kind
    ? `<b>${esc(src.state)}</b> · ${esc(src.kind)} · ${src.received} new events${src.last_ok ? ` · last ok ${esc(src.last_ok.slice(11, 19))}` : ""}${src.error ? `<br><span style="color:#fca5a5">${esc(src.error)}</span>` : ""}<br><span title="${esc(src.detail)}">${esc((src.detail || "").slice(-60))}</span>`
    : "Not connected.";
  const j = st.judge;
  $("hJudge").textContent = `${j.active_provider}/${j.active_model}${j.active === "fallback" ? " (fallback)" : ""}${j.enabled ? "" : " · paused"}`;
  $("hQueue").textContent = run ? `${run.queue}${run.judging ? ` (+${run.judging} judging)` : ""}` : "0";
  const tg = $("jToggle");
  tg.textContent = j.enabled ? "Pause judging" : "Resume judging";
  tg.classList.toggle("paused", !j.enabled);
  $("jPrimary").classList.toggle("hidden", j.active !== "fallback");
  const last = j.last || {};
  $("jInfo").innerHTML = [
    run ? `judged ${run.judged}/${run.n_items} · errors ${run.judge_errors}` : "",
    last.ts ? `last call ${esc(last.provider)}/${esc(last.model)}: ${last.ok ? `${last.judged}/${last.n} ok` : `<span style="color:#fca5a5">${esc(last.kind)}: ${esc((last.error || "").slice(0, 140))}</span>`} in ${last.latency_s}s` : "no judge calls yet",
    j.busy ? "⏳ judging…" : "",
  ].filter(Boolean).join("<br>");
  const b = st.banner;
  $("banner").classList.toggle("hidden", !b);
  if (b) { $("banner").className = `banner ${b.level === "error" ? "error" : ""}`; $("bannerText").textContent = `${b.ts.slice(11, 19)} · ${b.text}`; }
}

// ------------------------------------------------------------------ scoreboard
$("sbStage").onchange = () => { S.sbStage = $("sbStage").value; loadScoreboard(); };
document.querySelectorAll("#sbGroup button").forEach((b) => (b.onclick = () => {
  S.sbGroup = b.dataset.g;
  document.querySelectorAll("#sbGroup button").forEach((x) => x.classList.toggle("active", x === b));
  loadScoreboard();
}));
async function loadScoreboard() {
  const sb = await api(`/api/scoreboard?${runQ()}stage=${encodeURIComponent(S.sbStage)}`);
  const sel = $("sbStage");
  sel.innerHTML = sb.stages.length ? sb.stages.map((s) => `<option>${esc(s)}</option>`).join("") : `<option value="">(no eval yet)</option>`;
  sel.value = sb.stage || "";
  const o = sb.overall;
  $("sbOverall").innerHTML = o && o.n ? `
    <div><div class="big ${o.fc_pct >= sb.target_pct ? "hit" : ""}">${pct(o.fc_pct)}</div><div class="lbl">fully correct (judge, ${o.judged}/${o.n} judged)</div></div>
    <div><div class="big">${pct(o.kw_pct)}</div><div class="lbl">keyword pass (${o.kw_pass}/${o.n})</div></div>
    <div><div class="big" style="font-size:16px;padding-top:6px">${o.correct} / ${o.partial} / ${o.wrong}</div><div class="lbl">correct / partial / wrong</div></div>` : `<div class="small">No eval items for this stage yet.</div>`;
  const rows = sb[S.sbGroup] || [];
  $("sbBars").innerHTML = rows.map((r) => `
    <div class="bar-row">
      <div class="bar-name" title="${esc(r.name)}">${esc(r.name)}</div>
      <div class="bars">
        <div class="bar fc" style="width:${r.fc_pct ?? 0}%"></div>
        <div class="bar kw" style="width:${r.kw_pct ?? 0}%"></div>
        <div class="target" style="left:${sb.target_pct}%"></div>
      </div>
      <div class="bar-val"><b class="${r.fc_pct >= sb.target_pct ? "hit" : ""}">${pct(r.fc_pct)}</b> · ${pct(r.kw_pct)} <span title="judged / items">(${r.judged}/${r.n})</span></div>
    </div>`).join("");
  renderComparison(sb);
}
function renderComparison(sb) {
  const sets = ["dev80", "v1", "v2", "v3"].filter((s) => sb.comparison.some((c) => c.sets[s]));
  if (!sb.comparison.length) { $("cmpTable").innerHTML = `<tr><td class="small">No stage results yet.</td></tr>`; return; }
  let h = `<tr><th>stage</th>${sets.map((s) => `<th colspan="2">${s}</th>`).join("")}<th colspan="2">all</th></tr>`;
  h += `<tr><th></th>${sets.map(() => `<th title="judge: fully correct %">judge</th><th title="keyword strict % from stage_result">kw</th>`).join("")}<th>judge</th><th>kw</th></tr>`;
  for (const c of sb.comparison) {
    const win = Object.values(c.sets).some((x) => x.winner);
    h += `<tr><td class="${win ? "win" : ""}">${esc(c.stage)}${win ? " ★" : ""}</td>`;
    for (const s of sets) {
      const x = c.sets[s];
      if (!x) { h += `<td>–</td><td>–</td>`; continue; }
      const kw = x.strict_pct ?? x.judge_kw_pct;
      h += `<td class="${x.judge_fc_pct >= sb.target_pct ? "hit" : ""}" title="${x.judge_judged}/${x.judge_n} judged">${pct(x.judge_fc_pct)}</td><td title="${x.passed ?? "?"}/${x.total ?? "?"} · concept ${pct(x.concept_pct)}">${pct(kw)}</td>`;
    }
    h += `<td class="${c.overall.fc_pct >= sb.target_pct ? "hit" : ""}">${pct(c.overall.fc_pct)}</td><td>${pct(c.overall.kw_pct)}</td></tr>`;
  }
  $("cmpTable").innerHTML = h;
}

// ------------------------------------------------------------------ feed
["fStage", "fSet", "fVerdict", "fPillar"].forEach((id) => ($(id).onchange = () => { S.feedDirty = true; renderFeed(); }));
let searchTimer = null;
$("fSearch").oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => { S.feedDirty = true; renderFeed(); }, 200); };

function syncFilterOptions() {
  const stages = [...new Set([...S.items.values()].map((i) => i.stage))];
  const pillars = [...new Set([...S.items.values()].map((i) => i.pillar))].sort();
  for (const [id, vals, all] of [["fStage", stages, "all stages"], ["fPillar", pillars, "all pillars"]]) {
    const sel = $(id), cur = sel.value;
    const opts = `<option value="">${all}</option>` + vals.map((v) => `<option>${esc(v)}</option>`).join("");
    if (sel.dataset.opts !== opts) { sel.innerHTML = opts; sel.dataset.opts = opts; sel.value = cur; }
  }
}
function matches(it) {
  const f = { stage: $("fStage").value, set: $("fSet").value, v: $("fVerdict").value, pillar: $("fPillar").value, q: $("fSearch").value.trim().toLowerCase() };
  if (f.stage && it.stage !== f.stage) return false;
  if (f.set && it.set !== f.set) return false;
  if (f.pillar && it.pillar !== f.pillar) return false;
  if (f.v) {
    if (f.v === "pending" && !(it.judge_state === "pending" || it.judge_state === "judging")) return false;
    if (f.v === "error" && it.judge_state !== "error") return false;
    if (f.v === "kwfail" && it.keyword_pass) return false;
    if (f.v === "disagree" && !(it.verdict && (it.verdict === "CORRECT") !== it.keyword_pass)) return false;
    if (["CORRECT", "PARTIAL", "WRONG"].includes(f.v) && it.verdict !== f.v) return false;
  }
  if (f.q && !`${it.id} ${it.question} ${it.answer}`.toLowerCase().includes(f.q)) return false;
  return true;
}
function itemHtml(it) {
  const vstate = it.verdict || it.judge_state || "pending";
  const vlabel = it.verdict || (it.judge_state === "judging" ? "judging…" : it.judge_state === "error" ? "judge error" : "pending");
  const gold = (it.gold_concepts || []).map((g) => g.join(" / ")).join("  |  ");
  return `<div class="item ${esc(it.verdict || "")}">
    <div class="item-head">
      <span class="badge b-set">${esc(it.set)}</span>
      <span class="badge b-stage">${esc(it.stage)}</span>
      <span class="meta">${esc(it.pillar)} · ${esc(it.category)} · ${esc(it.id)}</span>
      <span class="badge ${it.keyword_pass ? "b-kw-pass" : "b-kw-fail"}" title="concept rate ${it.concept_rate ?? "?"}">KW ${it.keyword_pass ? "PASS" : "MISS"}</span>
      <span class="badge b-${esc(vstate)}">${esc(vlabel)}</span>
    </div>
    <div class="q">${esc(it.question)}</div>
    <div class="a">${esc(it.answer)} <span class="small">(${it.n_words} words)</span></div>
    <div class="gold">Gold: ${esc(gold || "—")}${it.gold_found ? "" : " <span class='small'>(id not found in local eval files)</span>"}</div>
    ${it.reference_answer ? `<div class="ref">Ref: ${esc(it.reference_answer)}</div>` : ""}
    ${it.reason ? `<div class="reason">${esc(it.reason)} <span class="who">— ${esc(it.judge_provider)}/${esc(it.judge_model)}${it.judge_cached ? " (same answer judged before)" : ""}</span></div>` : ""}
  </div>`;
}
function renderFeed() {
  if (!S.feedDirty) return;
  S.feedDirty = false;
  syncFilterOptions();
  const all = [...S.items.values()].sort((a, b) => (b.seq ?? 0) - (a.seq ?? 0));
  const shown = all.filter(matches);
  $("feedCount").textContent = `${shown.length} of ${all.length}${shown.length > 200 ? " (newest 200 shown)" : ""}`;
  const feed = $("feed");
  const keepScroll = feed.scrollTop;
  feed.innerHTML = shown.length ? shown.slice(0, 200).map(itemHtml).join("") : `<div class="empty">No questions yet. Connect a source on the left.</div>`;
  feed.scrollTop = keepScroll;
}

// ------------------------------------------------------------------ polling
let polling = false, lastSbRev = -1, lastSbAt = 0;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const st = await api(`/api/state?${runQ()}`);
    S.state = st;
    if (!S.configLoaded) { applyJudgeConfig(st.judge); applySourceConfig(st.source_config); }
    if (!S.userPickedRun && st.current && S.run !== st.current) { S.run = st.current; resetView(); }
    renderHeader(st);
    if (st.run) {
      if (st.run.rev !== S.rev) {
        const d = await api(`/api/items?${runQ()}since_rev=${S.rev}`);
        for (const it of d.items) S.items.set(it.key, it);
        if (d.items.length) S.feedDirty = true;
        S.rev = d.rev;
      }
      if (st.run.n_train > S.trainNext) {
        const t = await api(`/api/train?${runQ()}since=${S.trainNext}`);
        S.logs.push(...t.logs); S.trainNext = t.next; S.boundaries = t.boundaries;
        updateChart();
      }
      if (S.rev !== lastSbRev && Date.now() - lastSbAt > 2500) { lastSbRev = S.rev; lastSbAt = Date.now(); loadScoreboard(); }
      renderFeed();
    }
  } catch (e) {
    $("hSrc").textContent = "dashboard server unreachable";
    $("hSrcDot").className = "dot err";
  } finally {
    polling = false;
  }
}

initChart();
loadModels().then(poll);
setInterval(poll, 2000);
