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
  openMore: new Set(), // feed items whose details are expanded (survives re-render)
  model: null,        // model_key being viewed (one run can hold several models)
  userPickedModel: false,
};
const mLabel = (m) => String(m || "").replace(/^qwen3[-_]?/i, "").toUpperCase() || m;

// ------------------------------------------------------------------ shared UI helpers (also used by datacheck.js)
const drawerDecided = { train: false, dc: false };
let currentView = location.hash === "#datacheck" ? "dc" : "train"; // kept in sync by datacheck.js setView
function setDrawer(open) {
  document.body.classList.toggle("drawer-open", open);
  $("settingsBtn").setAttribute("aria-expanded", String(open));
}
// Open the settings drawer once per view when nothing is running yet; after that the user decides.
// Only the visible view decides (both views keep polling in the background).
function decideDrawer(view, open) {
  if (drawerDecided[view] || view !== currentView) return;
  drawerDecided[view] = true;
  setDrawer(open);
}
$("settingsBtn").onclick = () => setDrawer(!document.body.classList.contains("drawer-open"));
$("drawerClose").onclick = () => setDrawer(false);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("drawer-open") && window.innerWidth < 1200) setDrawer(false);
});
let toastTimer = null;
function notify(msg, level = "info") {
  const t = $("toast");
  t.textContent = msg;
  t.className = `toast ${level === "error" ? "error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), level === "error" ? 9000 : 6000);
}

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
const runQ = () => (S.run ? `run=${encodeURIComponent(S.run)}&` : "") + (S.model ? `model=${encodeURIComponent(S.model)}&` : "");

// ------------------------------------------------------------------ loss chart
const C = { accent: "#7ba4dc", text: "#b9bec4", muted: "#868d95", faint: "#5b6168", grid: "rgba(255,255,255,0.05)" };
const boundaryPlugin = {
  id: "stageBoundaries",
  afterDatasetsDraw(chart) {
    const { ctx, chartArea, scales } = chart;
    ctx.save();
    ctx.font = "11px system-ui, 'Segoe UI', sans-serif";
    let lastLabelEnd = -Infinity;
    for (const b of S.boundaries) {
      const x = scales.x.getPixelForValue(b.gstep);
      if (x < chartArea.left - 1 || x > chartArea.right) continue;
      ctx.strokeStyle = C.faint;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, chartArea.top); ctx.lineTo(Math.round(x) + 0.5, chartArea.bottom); ctx.stroke();
      ctx.setLineDash([]);
      if (x + 4 > lastLabelEnd) { // skip labels that would overlap the previous one
        ctx.fillStyle = C.muted;
        ctx.fillText(b.stage, x + 4, chartArea.top + 11);
        lastLabelEnd = x + 4 + ctx.measureText(b.stage).width + 6;
      }
    }
    ctx.restore();
  },
};
let chart = null;
function initChart() {
  if (!window.Chart) { $("lossInfo").textContent = "Chart.js could not load from the CDN"; return; }
  Chart.defaults.color = C.muted;
  Chart.defaults.borderColor = C.grid;
  Chart.defaults.font.family = "system-ui, 'Segoe UI', sans-serif";
  Chart.defaults.font.size = 11;
  chart = new Chart($("lossChart"), {
    type: "line",
    data: { datasets: [
      { label: "train loss", data: [], borderColor: C.accent, backgroundColor: C.accent, borderWidth: 1.4, pointRadius: 0, tension: 0.2 },
      { label: "eval loss", data: [], borderColor: C.text, backgroundColor: C.text, borderWidth: 0, pointRadius: 3, showLine: false },
    ] },
    options: {
      animation: false, responsive: true, maintainAspectRatio: false, parsing: false,
      interaction: { mode: "nearest", intersect: false },
      scales: {
        x: { type: "linear", grid: { display: false }, title: { display: true, text: "step, cumulative across stages" } },
        y: { title: { display: false }, border: { display: false } },
      },
      plugins: {
        legend: { position: "top", align: "end", labels: { boxWidth: 8, boxHeight: 2 } },
        tooltip: { backgroundColor: "#1b1f23", borderColor: "#343940", borderWidth: 1, titleColor: "#e4e6e9", bodyColor: "#b9bec4",
          callbacks: { title: (ctx) => {
            const l = S.logs[ctx[0].raw.i];
            return l ? `${l.stage} step ${l.step}/${l.max_steps ?? "?"} · epoch ${l.epoch ?? "?"}` : "";
          } } },
      },
    },
    plugins: [boundaryPlugin],
  });
}
function updateChart() {
  const last = S.logs[S.logs.length - 1];
  $("hStep").textContent = last ? `${last.stage} ${last.step} / ${last.max_steps ?? "?"}` : "–";
  $("hStepBar").style.width = last && last.max_steps ? `${Math.min(100, (100 * last.step) / last.max_steps)}%` : "0";
  if (!chart) return;
  chart.data.datasets[0].data = S.logs.map((l, i) => ({ x: l.gstep, y: l.loss, i })).filter((p) => p.y != null);
  chart.data.datasets[1].data = S.logs.map((l, i) => ({ x: l.gstep, y: l.eval_loss, i })).filter((p) => p.y != null);
  chart.update("none");
  $("lossInfo").textContent = last ? `loss ${last.loss?.toFixed?.(4) ?? last.loss} · lr ${last.lr != null ? Number(last.lr).toExponential(2) : "–"}` : "";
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
  try { const r = await post("/api/judge/once", { n: parseInt($("jBatch").value, 10) || 10 }); if (r.note) notify(r.note); }
  catch (e) { notify(e.message, "error"); }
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
  try { await post("/api/source", body); S.run = null; resetView(); poll(); } catch (e) { notify(e.message, "error"); }
};
$("srcStop").onclick = async () => { await post("/api/source/stop"); poll(); };
function applySourceConfig(sc) {
  $("srcUrl").value = sc.url || ""; $("srcToken").value = sc.token || "";
  $("srcPath").value = sc.path || ""; $("srcReplayPath").value = sc.replay_path || "";
  $("srcSpeed").value = String(sc.speed ?? 20);
  setSrcTab(sc.kind || "remote");
}

// ------------------------------------------------------------------ run selection
$("runSelect").onchange = () => {
  S.run = $("runSelect").value || null; S.userPickedRun = true; S.model = null; S.userPickedModel = false; resetView(); poll();
};
function resetView() {
  S.rev = 0; S.items.clear(); S.trainNext = 0; S.logs = []; S.boundaries = []; S.sbStage = ""; S.feedDirty = true;
  lastSbRev = -1; lastSbAt = 0;
  updateChart();
}
function pickModel(m) {
  if (m === S.model) return;
  S.model = m; S.userPickedModel = true; resetView(); poll();
}
function renderModelSeg(run) {
  const seg = $("modelSeg");
  const models = run?.models || [];
  seg.classList.toggle("hidden", models.length < 2);
  const html = models.map((m) => `<button data-m="${esc(m)}" title="${esc(m)}${m === run.active_model ? " (training now)" : ""}" class="${m === S.model ? "active" : ""} ${m === run.active_model ? "training" : ""}">${esc(mLabel(m))}</button>`).join("");
  if (seg.dataset.html !== html) {
    seg.innerHTML = html; seg.dataset.html = html;
    seg.querySelectorAll("button").forEach((b) => (b.onclick = () => pickModel(b.dataset.m)));
  }
}

// ------------------------------------------------------------------ header
const LIVE_STATES = new Set(["live", "replaying", "connecting", "waiting"]);
function renderHeader(st) {
  const runs = st.runs || [];
  const sel = $("runSelect");
  const want = S.run || st.current || "";
  const opts = runs.length ? runs.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("") : `<option value="">no run yet</option>`;
  if (sel.dataset.opts !== opts) { sel.innerHTML = opts; sel.dataset.opts = opts; }
  sel.value = want;
  const run = st.run;
  $("hModel").textContent = run?.model_key || "–";
  $("hStage").textContent = run?.stage || "–";
  $("hStatus").textContent = run ? (run.status_message || run.status_stage || "running") : "waiting for events";
  $("hStatus").title = $("hStatus").textContent;
  const src = st.source;
  decideDrawer("train", !LIVE_STATES.has(src.state));
  const dot = $("hSrcDot");
  dot.className = "dot " + ({ live: "live", replaying: "live", connecting: "warn", waiting: "warn", ended: "", idle: "" }[src.state] ?? "err");
  $("hSrc").textContent = src.kind ? `${src.kind} · ${src.state}` : "not connected";
  $("hSrc").title = src.detail || "";
  $("srcInfo").innerHTML = src.kind
    ? `<b>${esc(src.state)}</b> · ${esc(src.kind)} · ${src.received} new events${src.last_ok ? ` · last ok ${esc(src.last_ok.slice(11, 19))}` : ""}${src.error ? `<br><span class="err-text">${esc(src.error)}</span>` : ""}<br><span title="${esc(src.detail)}">${esc((src.detail || "").slice(-60))}</span>`
    : "Not connected.";
  const j = st.judge;
  $("hJudge").textContent = `${j.active_provider}/${j.active_model}${j.active === "fallback" ? " (fallback)" : ""}${j.enabled ? "" : " · paused"}`;
  $("hQueue").textContent = run
    ? `${run.queue}${run.judging ? ` + ${run.judging} judging` : ""}${run.queue_all_models != null && run.queue_all_models !== run.queue ? ` (${run.queue_all_models} all models)` : ""}`
    : "0";
  renderModelSeg(run);
  const tg = $("jToggle");
  tg.textContent = j.enabled ? "Pause judging" : "Resume judging";
  tg.classList.toggle("paused", !j.enabled);
  $("jPrimary").classList.toggle("hidden", j.active !== "fallback");
  const last = j.last || {};
  $("jInfo").innerHTML = [
    run ? `judged ${run.judged}/${run.n_items} · errors ${run.judge_errors}` : "",
    last.ts ? `last call ${esc(last.provider)}/${esc(last.model)}: ${last.ok ? `${last.judged}/${last.n} ok` : `<span class="err-text">${esc(last.kind)}: ${esc((last.error || "").slice(0, 140))}</span>`} in ${last.latency_s}s` : "no judge calls yet",
    j.busy ? "judging a batch now" : "",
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
function statCell(name, r, target, extra) {
  const v = r.fc_pct;
  const hit = v !== null && v !== undefined && v >= target;
  const gap = v === null || v === undefined ? "" : hit ? `<span class="gap">at target</span>` : `<span class="gap">${(target - v).toFixed(1)} below</span>`;
  return `<div class="stat ${hit ? "hit" : ""}">
    <div class="stat-name"><b>${esc(name)}</b></div>
    <div class="stat-value">${v === null || v === undefined ? "–" : `${v.toFixed(1)}<span class="u">%</span>`}</div>
    <div class="stat-meter"><i style="width:${v ?? 0}%"></i><b style="left:${target}%"></b></div>
    <div class="stat-sub">${gap ? `${gap}<br>` : ""}${r.judged}/${r.n} judged · keyword ${pct(r.kw_pct)}${extra ? `<br>${extra}` : ""}</div>
  </div>`;
}
function renderModelCmp(sb) {
  const ms = sb.model_summary || [];
  const box = $("modelCmp");
  box.classList.toggle("hidden", ms.length < 2);
  if (ms.length < 2) return;
  const sets = ["dev80", "v1", "v2", "v3"].filter((s) => ms.some((m) => m.sets[s]));
  const best = {};
  for (const s of sets) best[s] = Math.max(...ms.map((m) => m.sets[s]?.fc_pct ?? -1));
  let h = `<table><tr><th>model</th>${sets.map((s) => `<th>${s}</th>`).join("")}<th>winner stage</th></tr>`;
  for (const m of ms) {
    h += `<tr><td>${esc(mLabel(m.model))}</td>`;
    for (const s of sets) {
      const x = m.sets[s];
      if (!x || x.fc_pct === null) { h += `<td class="kw" title="${x ? `${esc(x.stage)} · not judged yet` : "not evaluated"}">–</td>`; continue; }
      const v = pct(x.fc_pct);
      h += `<td class="${x.fc_pct >= sb.target_pct ? "hit" : ""}" title="${esc(x.stage)} · ${x.correct}/${x.judged} correct, ${x.judged}/${x.n} judged">${ms.length > 1 && x.fc_pct === best[s] ? `<b>${v}</b>` : v}<span class="st">${esc(x.stage)}</span></td>`;
    }
    h += `<td class="kw">${esc(m.winner_stage || "–")}</td></tr>`;
  }
  box.innerHTML = `<div class="headline-head"><h2>Models side by side</h2><span class="muted">fully correct at the winner stage, else the latest stage with that set</span></div>${h}</table>`;
}
async function loadScoreboard() {
  const forModel = S.model;
  const sb = await api(`/api/scoreboard?${runQ()}stage=${encodeURIComponent(S.sbStage)}`);
  if (forModel !== S.model) return; // the user switched model while this was in flight
  renderModelCmp(sb);
  const sel = $("sbStage");
  sel.innerHTML = sb.stages.length ? sb.stages.map((s) => `<option>${esc(s)}</option>`).join("") : `<option value="">no eval yet</option>`;
  sel.value = sb.stage || "";
  $("sbTarget").textContent = `· target ${sb.target_pct}%`;
  const o = sb.overall;
  const sets = sb.by_set || [];
  $("sbOverall").innerHTML = o && o.n
    ? sets.length === 1
      ? statCell(sets[0].name, sets[0], sb.target_pct, `${o.correct} correct · ${o.partial} partial · ${o.wrong} wrong`)
      : sets.map((r) => statCell(r.name, r, sb.target_pct)).join("") +
        statCell("all sets", o, sb.target_pct, `${o.correct} correct · ${o.partial} partial · ${o.wrong} wrong`)
    : `<div class="muted span-all">${sb.stages.length ? "No eval items for this stage yet." : `No eval results for ${esc(mLabel(sb.model) || "this model")} yet.`}</div>`;
  const rows = sb[S.sbGroup] || [];
  $("sbBars").innerHTML = rows.length ? rows.map((r) => `
    <div class="bar-row">
      <div class="bar-name" title="${esc(r.name)}">${esc(r.name)}</div>
      <div class="bars">
        <div class="bar fc" style="width:${r.fc_pct ?? 0}%"></div>
        <div class="bar kw" style="width:${r.kw_pct ?? 0}%"></div>
        <div class="target" style="left:${sb.target_pct}%"></div>
      </div>
      <div class="bar-val"><b class="${r.fc_pct >= sb.target_pct ? "hit" : ""}">${pct(r.fc_pct)}</b> · ${pct(r.kw_pct)} <span title="judged / items">${r.judged}/${r.n}</span></div>
    </div>`).join("") : `<div class="muted">Nothing to break down yet.</div>`;
  renderComparison(sb);
}
function renderComparison(sb) {
  const sets = ["dev80", "v1", "v2", "v3"].filter((s) => sb.comparison.some((c) => c.sets[s]));
  if (!sb.comparison.length) { $("cmpTable").innerHTML = `<tr><td class="muted">No stage results yet.</td></tr>`; return; }
  let h = `<tr><th>stage</th>${sets.map((s) => `<th colspan="2" class="grp">${s}</th>`).join("")}<th colspan="2" class="grp">all</th></tr>`;
  h += `<tr class="sub"><th></th>${sets.map(() => `<th title="judge: fully correct %">judge</th><th title="keyword strict % from stage_result">kw</th>`).join("")}<th>judge</th><th>kw</th></tr>`;
  for (const c of sb.comparison) {
    const win = Object.values(c.sets).some((x) => x.winner);
    h += `<tr><td class="${win ? "win" : ""}">${esc(c.stage)}</td>`;
    for (const s of sets) {
      const x = c.sets[s];
      if (!x) { h += `<td class="kw">–</td><td class="kw">–</td>`; continue; }
      const kw = x.strict_pct ?? x.judge_kw_pct;
      h += `<td class="${x.judge_fc_pct >= sb.target_pct ? "hit" : ""}" title="${x.judge_judged}/${x.judge_n} judged">${pct(x.judge_fc_pct)}</td><td class="kw" title="${x.passed ?? "?"}/${x.total ?? "?"} · concept ${pct(x.concept_pct)}">${pct(kw)}</td>`;
    }
    h += `<td class="${c.overall.fc_pct >= sb.target_pct ? "hit" : ""}">${pct(c.overall.fc_pct)}</td><td class="kw">${pct(c.overall.kw_pct)}</td></tr>`;
  }
  $("cmpTable").innerHTML = h;
}

// ------------------------------------------------------------------ feed
["fStage", "fSet", "fVerdict", "fPillar"].forEach((id) => ($(id).onchange = () => { S.feedDirty = true; renderFeed(); }));
let searchTimer = null;
$("fSearch").oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => { S.feedDirty = true; renderFeed(); }, 200); };
// <details> toggle does not bubble; listen in the capture phase so open rows stay open across re-renders.
$("feed").addEventListener("toggle", (e) => {
  const k = e.target.dataset && e.target.dataset.key;
  if (!k) return;
  if (e.target.open) S.openMore.add(k); else S.openMore.delete(k);
}, true);

function syncFilterOptions() {
  const stages = [...new Set([...S.items.values()].map((i) => i.stage))];
  const pillars = [...new Set([...S.items.values()].map((i) => i.pillar))].sort();
  for (const [id, vals, all] of [["fStage", stages, "All stages"], ["fPillar", pillars, "All pillars"]]) {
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
const VLABEL = { CORRECT: "Correct", PARTIAL: "Partial", WRONG: "Wrong" };
function itemHtml(it) {
  const vstate = it.verdict || it.judge_state || "pending";
  const vlabel = VLABEL[it.verdict] || (it.judge_state === "judging" ? "judging" : it.judge_state === "error" ? "judge error" : "pending");
  const gold = (it.gold_concepts || []).map((g) => g.join(" / ")).join("  |  ");
  const sep = `<span class="sep">·</span>`;
  return `<article class="item">
    <div class="item-top">
      <div class="q">${esc(it.question)}</div>
      <span class="verdict v-${esc(vstate)}">${esc(vlabel)}</span>
    </div>
    <div class="a">${esc(it.answer)}<span class="wc">${it.n_words}w</span></div>
    ${it.reason ? `<div class="reason">${esc(it.reason)}</div>` : ""}
    <div class="meta">${esc(it.set)}${sep}${esc(it.stage)}${sep}${esc(it.pillar)}${sep}${esc(it.category)}${sep}<span class="${it.keyword_pass ? "" : "kw-miss"}" title="concept rate ${it.concept_rate ?? "?"}">keyword ${it.keyword_pass ? "pass" : "miss"}</span>${sep}<span class="id">${esc(it.id)}</span></div>
    <details class="more" data-key="${esc(it.key)}"${S.openMore.has(it.key) ? " open" : ""}>
      <summary>gold and reference</summary>
      <div class="more-body">
        <p><span class="k">Gold:</span> ${esc(gold || "—")}${it.gold_found ? "" : " <span class='k'>(id not found in local eval files)</span>"}</p>
        ${it.reference_answer ? `<p><span class="k">Reference:</span> ${esc(it.reference_answer)}</p>` : ""}
        ${it.reason ? `<p class="k">Judged by ${esc(it.judge_provider)}/${esc(it.judge_model)}${it.judge_cached ? " (same answer judged before)" : ""}</p>` : ""}
      </div>
    </details>
  </article>`;
}
function renderFeed() {
  if (!S.feedDirty) return;
  S.feedDirty = false;
  syncFilterOptions();
  const all = [...S.items.values()].sort((a, b) => (b.seq ?? 0) - (a.seq ?? 0));
  const shown = all.filter(matches);
  $("feedCount").textContent = `${shown.length} of ${all.length}${shown.length > 200 ? ", newest 200 shown" : ""}`;
  const feed = $("feed");
  const keepScroll = feed.scrollTop;
  feed.innerHTML = shown.length ? shown.slice(0, 200).map(itemHtml).join("")
    : `<div class="empty">${all.length ? "No questions match the filters."
      : LIVE_STATES.has(S.state?.source?.state) ? `No eval questions for ${esc(mLabel(S.model) || "this model")} yet. They appear after the first eval.`
      : "No questions yet. Connect a source in Settings."}</div>`;
  feed.scrollTop = keepScroll;
}

// ------------------------------------------------------------------ polling
let polling = false, lastSbRev = -1, lastSbAt = 0;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    let st = await api(`/api/state?${runQ()}`);
    if (!S.userPickedRun && st.current && S.run !== st.current) { S.run = st.current; S.model = null; S.userPickedModel = false; resetView(); st = await api(`/api/state?${runQ()}`); }
    // Model: follow the one training now unless the user picked one; the server falls back to the active model.
    if (st.run) {
      if (S.userPickedModel && !(st.run.models || []).includes(S.model)) S.userPickedModel = false;
      const want = S.userPickedModel ? S.model : (st.run.active_model || st.run.model_key);
      if (want && want !== S.model) {
        const wasSet = S.model !== null;
        S.model = want;
        if (wasSet) resetView();
        if (st.run.model_key !== want) st = await api(`/api/state?${runQ()}`);
      }
    }
    S.state = st;
    if (!S.configLoaded) { applyJudgeConfig(st.judge); applySourceConfig(st.source_config); }
    renderHeader(st);
    if (st.run) {
      const forModel = S.model; // drop responses that arrive after the user switched model
      if (st.run.rev !== S.rev) {
        const d = await api(`/api/items?${runQ()}since_rev=${S.rev}`);
        if (S.model !== forModel) return;
        for (const it of d.items) S.items.set(it.key, it);
        if (d.items.length) S.feedDirty = true;
        S.rev = d.rev;
      }
      if (st.run.n_train > S.trainNext) {
        const t = await api(`/api/train?${runQ()}since=${S.trainNext}`);
        if (S.model !== forModel) return;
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
