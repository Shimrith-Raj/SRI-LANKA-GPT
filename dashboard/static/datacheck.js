// Data check screen: an independent model re-checks a sample of teacher-generated training data.
// Every piece of data text is put in the page with textContent / text nodes, never innerHTML.
(() => {
  const $ = (id) => document.getElementById(id);
  const fmt = (v) => (v === null || v === undefined ? "–" : `${v.toFixed(1)}%`);
  const KINDS = ["rewrite", "pairs", "short_sft", "false_premise"];
  const FTYPES = ["unsupported_claim", "wrong_fact", "contradicts_source", "wrong_entity_swap", "does_not_answer", "premise_not_corrected", "other"];

  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") e.className = v;
      else if (k === "style") Object.assign(e.style, v);
      else e.setAttribute(k, v);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      e.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return e;
  }
  const clear = (node, ...kids) => { node.replaceChildren(...kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false)); };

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

  const D = { sid: null, rev: 0, items: new Map(), models: { claude: [], antigravity: [] }, cfgLoaded: false, st: null, dirty: true, view: "train" };

  // ------------------------------------------------------------------ view switching
  function setView(view) {
    D.view = view;
    currentView = view; // shared with app.js (drawer auto-open)
    document.querySelectorAll("#viewTabs .tab").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $("sideTrain").classList.toggle("hidden", view !== "train");
    $("mainTrain").classList.toggle("hidden", view !== "train");
    $("sideDc").classList.toggle("hidden", view !== "dc");
    $("mainDc").classList.toggle("hidden", view !== "dc");
    history.replaceState(null, "", view === "dc" ? "#datacheck" : location.pathname);
    if (view === "dc") { loadModels().then(poll); loadSessions(); }
  }
  document.querySelectorAll("#viewTabs .tab").forEach((b) => (b.onclick = () => setView(b.dataset.view)));

  // ------------------------------------------------------------------ models / checker config
  function fillModels(sel, provider, value) {
    const list = D.models[provider] || [];
    const opts = list.map((m) => el("option", { value: m.id }, m.name && m.name !== m.id ? `${m.id} — ${m.name}` : m.id));
    if (value && !list.some((m) => m.id === value)) opts.unshift(el("option", { value }, value));
    clear(sel, opts);
    if (value) sel.value = value;
  }
  async function loadModels(refresh = false) {
    D.models = refresh ? await post("/api/models/refresh") : await api("/api/models");
    if (D.st) applyConfig(D.st.config, true);
  }
  function applyConfig(c, force = false) {
    if (D.cfgLoaded && !force) return;
    D.cfgLoaded = true;
    $("dcProvider").value = c.provider;
    fillModels($("dcModel"), c.provider, c.model);
    $("dcFbProvider").value = c.fallback_provider;
    fillModels($("dcFbModel"), c.fallback_provider, c.fallback_model);
    $("dcBatch").value = c.batch_size;
  }
  async function sendConfig() {
    try {
      await post("/api/dc/config", {
        provider: $("dcProvider").value, model: $("dcModel").value,
        fallback_provider: $("dcFbProvider").value, fallback_model: $("dcFbModel").value,
        batch_size: parseInt($("dcBatch").value, 10) || 8,
      });
    } catch (e) { notify(e.message, "error"); }
    poll();
  }
  const defModel = (p) => (p === "claude" ? "sonnet" : "gemini-helium-low");
  $("dcProvider").onchange = () => { fillModels($("dcModel"), $("dcProvider").value, defModel($("dcProvider").value)); sendConfig(); };
  $("dcFbProvider").onchange = () => { fillModels($("dcFbModel"), $("dcFbProvider").value, defModel($("dcFbProvider").value)); sendConfig(); };
  ["dcModel", "dcFbModel", "dcBatch"].forEach((id) => ($(id).onchange = sendConfig));
  $("dcRefresh").onclick = async () => { $("dcRefresh").disabled = true; try { await loadModels(true); } finally { $("dcRefresh").disabled = false; } };

  // ------------------------------------------------------------------ folder / sample / run controls
  const folderValue = () => $("dcFolder").value.trim().replace(/^"|"$/g, "");
  async function doLoad() {
    $("dcLoad").disabled = true;
    try { await post("/api/dc/load", { folder: folderValue() }); resetItems(); }
    catch (e) { notify(e.message, "error"); }
    finally { $("dcLoad").disabled = false; poll(); }
  }
  async function doDraw() {
    $("dcDraw").disabled = true;
    try {
      await post("/api/dc/sample", { size: parseInt($("dcSize").value, 10) || 60, seed: parseInt($("dcSeed").value, 10) || 0, allocation: $("dcAlloc").value });
      resetItems(); loadSessions();
    } catch (e) { notify(e.message, "error"); }
    finally { $("dcDraw").disabled = false; poll(); }
  }
  $("dcLoad").onclick = doLoad;
  $("dcDraw").onclick = doDraw;
  $("dcStart").onclick = async () => {
    try { const r = await post("/api/dc/start"); if (r.note) notify(r.note); } catch (e) { notify(e.message, "error"); }
    poll();
  };
  $("dcStop").onclick = async () => { await post("/api/dc/stop"); poll(); };
  $("dcRetry").onclick = async () => { await post("/api/dc/retry_errors"); poll(); };
  $("dcPrimary").onclick = async () => { await post("/api/dc/use_primary"); poll(); };
  $("dcBannerClose").onclick = async () => { await post("/api/dc/banner/dismiss"); poll(); };
  $("dcExport").onclick = async () => {
    try { const r = await post("/api/dc/export_failed"); notify(`Wrote ${r.n} failed id${r.n === 1 ? "" : "s"} to\n${r.path}`); }
    catch (e) { notify(e.message, "error"); }
  };
  async function loadSessions() {
    try {
      const list = await api("/api/dc/sessions");
      D.sessions = list;
      clear($("dcSessions"), el("option", { value: "" }, "(previous checks)"),
        list.map((s, i) => el("option", { value: String(i) }, `${s.name} · ${s.judged}/${s.sampled} judged · seed ${s.seed} · ${s.folder.split(/[\\/]/).slice(-1)[0]}`)));
    } catch (_) {}
  }
  $("dcSessions").onchange = async () => {
    const s = (D.sessions || [])[parseInt($("dcSessions").value, 10)];
    if (!s) return;
    $("dcFolder").value = s.folder; $("dcSize").value = s.size; $("dcSeed").value = s.seed; $("dcAlloc").value = s.allocation || "equal";
    await doLoad();
    await doDraw();
    $("dcSessions").value = "";
  };

  // ------------------------------------------------------------------ feed filters
  ["dcFKind", "dcFVerdict", "dcFType", "dcFOrder"].forEach((id) => ($(id).onchange = () => { D.dirty = true; renderFeed(); }));
  let searchTimer = null;
  $("dcFSearch").oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => { D.dirty = true; renderFeed(); }, 200); };
  clear($("dcFType"), el("option", { value: "" }, "all failure types"), FTYPES.map((t) => el("option", { value: t }, t)));

  function resetItems() { D.sid = null; D.rev = 0; D.items.clear(); D.dirty = true; }

  // ------------------------------------------------------------------ rendering: sidebar + header
  function renderData(st) {
    const d = st.data;
    if (!d) { clear($("dcDataInfo"), "Nothing loaded."); return; }
    const missing = Object.entries(d.files).filter(([, f]) => !f.present).map(([n]) => n);
    const rows = KINDS.map((k) => {
      const c = d.per_kind[k];
      return el("tr", {}, el("td", {}, k), el("td", {}, c.items), el("td", {}, c.checkable),
        el("td", {}, d.has_verify ? `${c.teacher_pass} / ${c.teacher_fail}` : "–"));
    });
    clear($("dcDataInfo"),
      el("div", { class: "kv" },
        el("span", { class: "k" }, "facts"), el("span", {}, `${d.facts} (normalize) · ${d.fact_bank} in fact bank`),
        el("span", { class: "k" }, "items"), el("span", {}, `${d.total_items} · ${d.total_checkable} with source facts`),
        missing.length ? el("span", { class: "k" }, "missing") : null,
        missing.length ? el("span", { class: "warn" }, missing.join(", ")) : null,
        d.bad_rows ? el("span", { class: "k" }, "skipped") : null,
        d.bad_rows ? el("span", { class: "warn" }, `${d.bad_rows} malformed rows`) : null),
      el("table", { class: "mini" },
        el("tr", {}, el("th", {}, "kind"), el("th", {}, "items"), el("th", {}, "checkable"), el("th", { title: "teacher verdicts from verify.jsonl: pass / fail" }, "P / F")),
        rows));
  }
  function renderSample(st) {
    const s = st.sample;
    if (!s) { clear($("dcSampleInfo"), st.data ? "Draw a sample." : "Load a folder, then draw a sample."); return; }
    const per = Object.entries(s.per_kind).map(([k, n]) => `${k} ${n}`).join(" · ");
    clear($("dcSampleInfo"),
      el("div", {}, el("b", {}, `${s.n} items`), ` (seed ${s.seed}, ${s.allocation})`), el("div", {}, per),
      el("div", { title: s.dir }, `${s.resumed ? "Resumed " : "Saved to "}runs/${s.name}`));
  }
  function renderJudge(st) {
    const j = st.judge, last = j.last || {};
    const sum = st.summary;
    const lines = [];
    if (sum) lines.push(el("div", {}, `judged ${sum.judged}/${sum.sampled} · errors ${sum.errors}`));
    if (last.ts) {
      lines.push(el("div", {}, `last call ${last.provider}/${last.model}: `,
        last.ok ? `${last.judged}/${last.n} ok` : el("span", { class: "err-text" }, `${last.kind}: ${(last.error || "").slice(0, 140)}`),
        ` in ${last.latency_s}s`));
    } else lines.push(el("div", {}, "no checker calls yet"));
    if (st.busy) lines.push(el("div", {}, "checking a batch now"));
    clear($("dcJudgeInfo"), lines);
    $("dcPrimary").classList.toggle("hidden", j.active !== "fallback");
    const running = st.running || st.busy;
    $("dcStart").disabled = !!st.running;
    $("dcLoad").disabled = running; $("dcDraw").disabled = running;
  }
  function renderHeader(st) {
    const d = st.data, s = st.sample, j = st.judge, sum = st.summary;
    $("dcHFolder").textContent = d ? d.folder : "–";
    $("dcHFolder").title = d ? d.folder : "";
    $("dcHSample").textContent = s ? `${s.n} · seed ${s.seed}` : "–";
    $("dcHJudge").textContent = `${j.provider}/${j.model}${j.active === "fallback" ? " (fallback)" : ""}`;
    const state = st.running ? "running" : st.busy ? "finishing call" : s && sum && sum.pending === 0 && sum.judged ? "done" : "idle";
    $("dcHState").textContent = state;
    $("dcHDot").className = "dot " + (state === "running" ? "live" : state === "finishing call" ? "warn" : "");
    $("dcHProgress").textContent = sum ? `${sum.judged}/${sum.sampled}${sum.errors ? ` · ${sum.errors} err` : ""}` : "0";
    const b = st.banner;
    $("dcBanner").classList.toggle("hidden", !b);
    if (b) { $("dcBanner").className = `banner ${b.level === "error" ? "error" : ""}`; $("dcBannerText").textContent = `${b.ts.slice(11, 19)} · ${b.text}`; }
  }

  // ------------------------------------------------------------------ rendering: summary
  function barRow(name, pctVal, lo, hi, valText, title) {
    const bars = el("div", { class: "bars" },
      el("div", { class: "bar fc", style: { width: `${pctVal ?? 0}%` } }),
      lo !== null && lo !== undefined ? el("div", { class: "bar ci", style: { left: `${lo}%`, width: `${Math.max(0.5, hi - lo)}%` } }) : null,
      el("div", { class: "target", style: { left: "90%" } }));
    return el("div", { class: "bar-row", title: title || null },
      el("div", { class: "bar-name", title: name }, name), bars, el("div", { class: "bar-val" }, valText));
  }
  function renderSummary(st) {
    const s = st.summary;
    if (!s) {
      clear($("dcOverall"), el("div", { class: "small" }, "Draw a sample and press Start."));
      clear($("dcKindBars")); clear($("dcProjection")); clear($("dcFailTypes")); clear($("dcAgreement"));
      return;
    }
    clear($("dcOverall"),
      el("div", {}, el("div", { class: `big ${s.pass_pct >= 90 ? "hit" : ""}` }, fmt(s.pass_pct)),
        el("div", { class: "lbl" }, `judge pass rate (${s.judged}/${s.sampled} judged)`)),
      el("div", {}, el("div", { class: "big mid" }, s.lo_pct === null ? "–" : `${fmt(s.lo_pct)} – ${fmt(s.hi_pct)}`),
        el("div", { class: "lbl" }, "95% interval for the sample")),
      el("div", {}, el("div", { class: "big mid" }, `${s.pass} / ${s.fail}`),
        el("div", { class: "lbl" }, `pass / fail${s.errors ? ` · ${s.errors} judge errors` : ""}${s.pending ? ` · ${s.pending} to go` : ""}`)));
    clear($("dcKindBars"), s.per_kind.filter((k) => k.sampled).map((k) =>
      barRow(k.kind, k.pass_pct, k.lo_pct, k.hi_pct,
        [el("b", { class: k.pass_pct >= 90 ? "hit" : "" }, fmt(k.pass_pct)), ` (${fmt(k.lo_pct)}–${fmt(k.hi_pct)}) · ${k.judged}/${k.sampled}`],
        `${k.pass} pass, ${k.fail} fail of ${k.judged} judged; ${k.population} checkable items of this kind in the folder`)));

    const projBlock = (p, label, note) => {
      if (!p) return null;
      return el("div", { class: "proj-block" },
        el("div", { class: "small" }, label),
        el("div", { class: "proj" },
          el("div", {}, el("div", { class: `big ${p.pass_pct >= 90 ? "hit" : ""}` }, fmt(p.pass_pct)), el("div", { class: "lbl" }, `pass, 95% ${fmt(p.lo_pct)} – ${fmt(p.hi_pct)}`)),
          el("div", {}, el("div", { class: "big" }, `≈ ${p.fail_items.toLocaleString()}`), el("div", { class: "lbl" }, `failing of ${p.population.toLocaleString()} items (${p.fail_lo.toLocaleString()} – ${p.fail_hi.toLocaleString()})`))),
        el("div", { class: "small" }, `${note} Based on ${p.n_judged} judged (effective n ${p.n_eff}).`,
          p.kinds_missing.length ? ` Not covered yet: ${p.kinds_missing.join(", ")} (${fmt(100 - p.coverage_pct)} of the data).` : ""));
    };
    const kept = projBlock(s.projection_kept, "Items the teacher kept (verify PASS), which is what training will use",
      "Only sampled items the teacher passed count here.");
    clear($("dcProjection"),
      s.projection_all || kept ? null : el("div", { class: "small" }, "Nothing judged yet."),
      projBlock(s.projection_all, "All generated items with source facts", "Each kind is weighted by its share of the folder."),
      kept);

    const maxFt = Math.max(1, ...Object.values(s.failure_types));
    clear($("dcFailTypes"), s.fail ? FTYPES.filter((t) => s.failure_types[t]).map((t) =>
      el("div", { class: "bar-row" }, el("div", { class: "bar-name" }, t),
        el("div", { class: "bars" }, el("div", { class: "bar ft", style: { width: `${100 * s.failure_types[t] / maxFt}%` } })),
        el("div", { class: "bar-val" }, el("b", {}, s.failure_types[t]), ` (${fmt(100 * s.failure_types[t] / s.fail)})`)))
      : el("div", { class: "small" }, s.judged ? "No failures so far." : "Nothing judged yet."));

    const a = s.agreement;
    if (!a.n) {
      clear($("dcAgreement"), el("div", { class: "small" }, st.data && st.data.has_verify
        ? "No judged item has a teacher verdict yet." : "No verify.jsonl in this folder, so there are no teacher verdicts to compare."));
    } else {
      clear($("dcAgreement"),
        el("div", { class: "overall" },
          el("div", {}, el("div", { class: "big" }, fmt(a.agree_pct)), el("div", { class: "lbl" }, `agree (${a.agree}/${a.n})`)),
          el("div", {}, el("div", { class: "big mid" }, a.kappa === null ? "–" : a.kappa.toFixed(2)), el("div", { class: "lbl" }, "Cohen's kappa"))),
        el("table", { class: "cm" },
          el("tr", {}, el("th", {}, ""), el("th", {}, "judge PASS"), el("th", {}, "judge FAIL")),
          el("tr", {}, el("td", {}, "teacher PASS"), el("td", { class: "agree" }, a.teacher_pass_judge_pass), el("td", { class: "dis", title: "the teacher kept these but the judge found a problem" }, a.teacher_pass_judge_fail)),
          el("tr", {}, el("td", {}, "teacher FAIL"), el("td", { class: "dis" }, a.teacher_fail_judge_pass), el("td", { class: "agree" }, a.teacher_fail_judge_fail))));
    }
  }

  // ------------------------------------------------------------------ rendering: feed
  function matches(it) {
    const k = $("dcFKind").value, v = $("dcFVerdict").value, t = $("dcFType").value, q = $("dcFSearch").value.trim().toLowerCase();
    if (k && it.kind !== k) return false;
    if (t && it.failure_type !== t) return false;
    if (v) {
      if (v === "pending" && !(it.state === "pending" || it.state === "judging")) return false;
      if (v === "error" && it.state !== "error") return false;
      if (v === "disagree" && !(it.verdict && it.teacher_verdict && it.verdict !== it.teacher_verdict)) return false;
      if ((v === "PASS" || v === "FAIL") && it.verdict !== v) return false;
    }
    if (q) {
      const hay = [it.id, it.question, it.text, it.reason, ...it.sources.flatMap((s) => s.atomic_facts)].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }
  // Source facts start open for FAIL items and closed otherwise; a user's own open/close is remembered.
  const srcOpen = new Map();
  $("dcFeed").addEventListener("toggle", (e) => {
    const id = e.target.dataset && e.target.dataset.id;
    if (id) srcOpen.set(id, e.target.open);
  }, true);
  function itemNode(it) {
    const vlabel = it.verdict ? (it.verdict === "PASS" ? "Pass" : "Fail") : it.state === "judging" ? "checking" : it.state === "error" ? "judge error" : "pending";
    const vclass = it.verdict || it.state || "pending";
    const sep = () => el("span", { class: "sep" }, "·");
    const meta = [it.kind, it.style, it.pillar].filter(Boolean).flatMap((x, i) => (i ? [sep(), x] : [x]));
    const teacher = it.teacher_verdict
      ? el("span", { title: it.teacher_reason ? `teacher reason: ${it.teacher_reason}` : "teacher self-check (verify.jsonl)" }, `teacher ${it.teacher_verdict.toLowerCase()}`)
      : el("span", { title: "no teacher verdict in verify.jsonl" }, "teacher –");
    const isOpen = srcOpen.has(it.id) ? srcOpen.get(it.id) : it.verdict === "FAIL";
    const sources = el("details", { class: "src", open: isOpen ? "" : null, "data-id": it.id },
      el("summary", {}, `source facts (${it.sources.reduce((n, s) => n + s.atomic_facts.length, 0)})`),
      el("div", { class: "src-body" }, it.sources.map((s, i) => [
        el("div", { class: "fact-head" }, it.sources.length > 1 ? `Fact ${"AB"[i] || i + 1} · ` : "", s.fact_id, s.entity ? ` · ${s.entity}` : ""),
        el("ul", {}, s.atomic_facts.map((f) => el("li", {}, f))),
        s.bank_answer ? el("div", { class: "bank", title: s.bank_source || null }, `Fact bank (context only, not used for grading): ${s.bank_question} → ${s.bank_answer}`) : null,
      ])));
    return el("article", { class: "item" },
      el("div", { class: "item-top" },
        el("div", { class: it.question ? "q" : "q text-only" }, it.question || it.text),
        el("span", { class: `verdict v-${vclass}`, title: it.failure_type || null }, it.failure_type ? `${vlabel} · ${it.failure_type}` : vlabel)),
      it.question ? el("div", { class: "a" }, it.text) : null,
      it.reason ? el("div", { class: "reason" }, it.reason, " ", el("span", { class: "who" }, `— ${it.judge_provider}/${it.judge_model}`)) : null,
      it.teacher_reason ? el("div", { class: "reason" }, `Teacher rejected it: ${it.teacher_reason}`) : null,
      el("div", { class: "meta" }, meta, sep(), teacher, sep(), el("span", { class: "id" }, it.id)),
      it.confusers && it.confusers.length ? el("div", { class: "ref" }, `Confusers: ${it.confusers.join(", ")}`) : null,
      sources);
  }
  function renderFeed() {
    if (!D.dirty) return;
    D.dirty = false;
    const all = [...D.items.values()];
    if ($("dcFOrder").value === "recent") all.sort((a, b) => (b.verdict ? b.rev : -1) - (a.verdict ? a.rev : -1) || a.order - b.order);
    else all.sort((a, b) => a.order - b.order);
    const shown = all.filter(matches);
    $("dcFeedCount").textContent = `${shown.length} of ${all.length}${shown.length > 300 ? " (first 300 shown)" : ""}`;
    const feed = $("dcFeed"), keep = feed.scrollTop;
    clear(feed, shown.length ? shown.slice(0, 300).map(itemNode)
      : el("div", { class: "empty" }, all.length ? "No items match the filters." : "No sample yet. Load a folder and draw a sample in Settings."));
    feed.scrollTop = keep;
  }

  // ------------------------------------------------------------------ polling
  let polling = false;
  async function poll() {
    if (D.view !== "dc" || polling) return;
    polling = true;
    try {
      let st = await api(`/api/dc/state?since_rev=${D.rev}`);
      const sid = st.sample ? st.sample.sid : null;
      if (sid !== D.sid) {
        const stale = D.rev !== 0;
        D.sid = sid; D.rev = 0; D.items.clear(); D.dirty = true;
        if (stale && sid) st = await api("/api/dc/state?since_rev=0");
      }
      D.st = st;
      decideDrawer("dc", !st.sample); // open the settings drawer on first visit when there is no sample yet
      if (!D.cfgLoaded) {
        applyConfig(st.config);
        $("dcFolder").value = st.config.folder || st.default_folder || "";
        $("dcSize").value = st.config.size; $("dcSeed").value = st.config.seed; $("dcAlloc").value = st.config.allocation || "equal";
      }
      for (const it of st.items) D.items.set(it.id, it);
      if (st.items.length) D.dirty = true;
      D.rev = st.rev;
      renderData(st); renderSample(st); renderJudge(st); renderHeader(st); renderSummary(st); renderFeed();
    } catch (e) {
      $("dcHState").textContent = "dashboard server unreachable";
      $("dcHDot").className = "dot err";
    } finally {
      polling = false;
    }
  }
  setInterval(poll, 2000);
  if (location.hash === "#datacheck") setView("dc");
})();
