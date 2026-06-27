"use strict";
/* RAG·DX frontend. Renders exactly what /diagnose returns — it never re-judges.
   All user-derived strings go in via textContent, never innerHTML. */

// --- verdict table — labels match the backend; colors live in CSS so the
//     theme toggle recolors everything (we set data-verdict, CSS picks the hue).
const VERDICT = {
  retrieval_miss:     { label: "RETRIEVAL MISS" },
  retrieval_noise:    { label: "RETRIEVAL NOISE" },
  generation_failure: { label: "GENERATION FAILURE" },
  incomplete:         { label: "INCOMPLETE" },
  healthy:            { label: "HEALTHY" },
  error:              { label: "ERROR" },
};

// signal-trace layout per verdict: where the line ruptures (node), each segment's
// state (flow = accent / broken = grey dashed), each stage label's state
// (ok = reached / fault = the rupture / dim = never reached), and the node symbol.
const SIGNAL = {
  retrieval_miss:     { q: "ok",  seg1: "flow",   node: "retrieval",  ret: "fault", seg2: "broken", gen: "dim",   sym: "✗" },
  retrieval_noise:    { q: "ok",  seg1: "flow",   node: "retrieval",  ret: "fault", seg2: "broken", gen: "dim",   sym: "✗" },
  generation_failure: { q: "ok",  seg1: "flow",   node: "generation", ret: "ok",    seg2: "flow",   gen: "fault", sym: "✗" },
  incomplete:         { q: "ok",  seg1: "flow",   node: "generation", ret: "ok",    seg2: "flow",   gen: "fault", sym: "≈" },
  healthy:            { q: "ok",  seg1: "flow",   node: null,         ret: "ok",    seg2: "flow",   gen: "ok",    sym: "✓" },
  error:              { q: "dim", seg1: "broken", node: "retrieval",  ret: "dim",   seg2: "broken", gen: "dim",   sym: "?" },
};

// verdicts that render as a quiet, collapsed card (header + question, click to open)
const COLLAPSED = new Set(["healthy"]);

// --- tiny DOM helpers -------------------------------------------------------
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}
function $(id) { return document.getElementById(id); }

// --- signal-trace (the signature element) ----------------------------------
function sigLabel(text, state, sym) {
  const s = el("span", "sig-label", sym ? `${text} ${sym}` : text);
  s.dataset.state = state;
  return s;
}
function sigSeg(state) {
  const d = el("div", "sig-seg");
  d.dataset.state = state;
  return d;
}
function sigNode() {
  const n = el("div", "sig-node");
  n.appendChild(el("div", "sig-node-dot"));
  return n;
}

// Build the pipeline graphic  query ─ retrieval ─ generation  with the rupture
// node at the failed stage. Hues come from CSS via data-verdict (theme-safe).
function signalTrace(verdict) {
  const c = SIGNAL[verdict] || SIGNAL.error;
  const t = el("div", "signal");
  t.dataset.verdict = verdict;
  t.setAttribute("role", "img");
  t.setAttribute("aria-label", `Signal trace — ${(VERDICT[verdict] || VERDICT.error).label}`);

  t.appendChild(sigLabel("query", c.q));
  t.appendChild(sigSeg(c.seg1));
  if (c.node === "retrieval") t.appendChild(sigNode());
  t.appendChild(sigLabel("retrieval", c.ret, c.node === "retrieval" ? c.sym : null));
  t.appendChild(sigSeg(c.seg2));
  if (c.node === "generation") t.appendChild(sigNode());
  const genSym = c.node === "generation" || verdict === "healthy" ? c.sym : null;
  t.appendChild(sigLabel("generation", c.gen, genSym));
  return t;
}

// proportional verdict-distribution bar: block widths ∝ counts (flex-grow = count).
function renderDistribution(summary) {
  const bar = el("div", "dist");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", "Verdict distribution");
  let any = false;
  for (const v of CHIP_ORDER) {
    const n = summary.counts[v] || 0;
    if (!n) continue;
    any = true;
    const block = el("div", "dist-block");
    block.dataset.verdict = v;
    block.style.flexGrow = String(n);
    block.appendChild(el("div", "dist-label", (VERDICT[v] || VERDICT.error).label));
    block.appendChild(el("div", "dist-n", n));
    bar.appendChild(block);
  }
  return any ? bar : null;
}

// --- summary block ----------------------------------------------------------
const CHIP_ORDER = [
  "retrieval_miss",
  "retrieval_noise",
  "generation_failure",
  "incomplete",
  "healthy",
  "error",
];

function renderSummary(data) {
  const s = data.summary;
  const wrap = el("section", "summary panel");
  wrap.appendChild(el("div", "verdict-eyebrow", "◢ VERDICT"));
  wrap.appendChild(el("h1", "headline", s.headline));
  const dist = renderDistribution(s);
  if (dist) wrap.appendChild(dist);
  wrap.appendChild(el("div", "counts-meta", `total ${s.total} · errors ${s.errors}`));
  return wrap;
}

// --- result card ------------------------------------------------------------
function column(label, text) {
  const col = el("div", "col");
  col.appendChild(el("div", "eyebrow", label));
  const block = el("div", "mono-block" + (text ? "" : " empty"), text || "(empty)");
  col.appendChild(block);
  return col;
}

function chunkRow(chunk) {
  const row = el("div", "chunk");
  const isAnswer = !!chunk.holds_answer;
  row.dataset.answer = isAnswer ? "true" : "false";

  row.appendChild(el("div", "chunk-rank", `[${chunk.n}]`));

  const meter = el("div", "chunk-meter");
  const fill = el("div", "chunk-meter-fill");
  const score = typeof chunk.score === "number" ? chunk.score : null;
  // width set after insertion so the transition runs
  fill.dataset.width = score === null ? "0" : String(Math.max(0, Math.min(1, score)) * 100);
  meter.appendChild(fill);
  row.appendChild(meter);

  row.appendChild(el("div", "chunk-score", score === null ? "—" : score.toFixed(2)));

  // crosshair marker on the answer chunk; paired with a text tag (not color-only)
  row.appendChild(el("div", "chunk-mark", isAnswer ? "▣" : ""));

  const textCell = el("div", "chunk-text", chunk.text || "");
  if (isAnswer) {
    const tag = el("span", "chunk-answer-tag", "ANSWER");
    tag.setAttribute("title", "Chunk flagged as holding the answer");
    textCell.appendChild(tag);
  }
  row.appendChild(textCell);
  return row;
}

function renderCard(r, index) {
  const meta = VERDICT[r.verdict] || VERDICT.error;
  const collapsed = COLLAPSED.has(r.verdict);
  const card = el("article", "card" + (collapsed ? " is-collapsed" : ""));
  card.dataset.verdict = r.verdict;

  // colored header bar: verdict label + index
  const bar = el("div", "card-bar");
  bar.appendChild(el("span", "tag", meta.label));
  bar.appendChild(el("span", "card-index", String(index + 1).padStart(2, "0")));
  card.appendChild(bar);

  const body = el("div", "card-body");
  body.appendChild(el("div", "question", r.question));
  card.appendChild(body);

  if (!collapsed) {
    // failure / error card — fully expanded and visually dominant.
    body.appendChild(cardDetail(r));
    return card;
  }

  // quiet healthy card — header + question only; click/Enter opens the full card.
  bar.setAttribute("role", "button");
  bar.setAttribute("tabindex", "0");
  bar.setAttribute("aria-expanded", "false");
  const expand = () => {
    if (!card.classList.contains("is-collapsed")) return;
    card.classList.remove("is-collapsed");
    bar.setAttribute("aria-expanded", "true");
    body.appendChild(cardDetail(r));
    // newly-added chunk meters missed the initial animation pass — fill them now.
    card.querySelectorAll(".chunk-meter-fill").forEach((f) => {
      f.style.width = (f.dataset.width || "0") + "%";
    });
  };
  bar.addEventListener("click", expand);
  bar.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); expand(); }
  });
  return card;
}

// The expanded detail shared by failure cards and click-expanded healthy cards:
// mini signal-trace, why, FIX, generated/expected, and the retrieved context.
function cardDetail(r) {
  const frag = document.createDocumentFragment();
  frag.appendChild(signalTrace(r.verdict));

  if (r.lead) {
    const why = el("div", "why");
    why.appendChild(el("p", null, r.lead));
    frag.appendChild(why);
  }
  if (r.fix) {
    const fix = el("div", "fix");
    fix.appendChild(el("span", "fix-label", "FIX → "));
    fix.appendChild(el("span", "fix-text", r.fix));
    frag.appendChild(fix);
  }

  const cols = el("div", "two-col");
  cols.appendChild(column("generated", r.generated_answer));
  cols.appendChild(column("expected", r.expected_answer));
  frag.appendChild(cols);

  const chunks = r.chunks || [];
  const ctx = el("details", "context");
  const summary = el("summary");
  summary.appendChild(el("span", "caret", "▸"));
  summary.appendChild(el("span", "eyebrow", `retrieved context · ${chunks.length}`));
  ctx.appendChild(summary);
  const list = el("div", "chunks");
  for (const c of chunks) list.appendChild(chunkRow(c));
  ctx.appendChild(list);
  ctx.addEventListener("toggle", () => {
    summary.querySelector(".caret").textContent = ctx.open ? "▾" : "▸";
  });
  frag.appendChild(ctx);
  return frag;
}

// --- render the whole report ------------------------------------------------
function render(data) {
  const root = $("results");
  root.replaceChildren();
  root.appendChild(renderSummary(data));
  (data.results || []).forEach((r, i) => root.appendChild(renderCard(r, i)));
  root.hidden = false;

  // animate meter/fill widths after layout (no-op visually under reduced motion)
  requestAnimationFrame(() => {
    root.querySelectorAll(".chunk-meter-fill").forEach((f) => {
      f.style.width = (f.dataset.width || "0") + "%";
    });
  });
}

// --- config + connection check ----------------------------------------------
async function loadConfig() {
  try {
    const res = await fetch("/config");
    const c = await res.json();
    $("cfg-model").textContent = c.model;
    $("cfg-base").textContent = c.base_url;
    $("cfg-style").textContent = c.api_style;
    const key = $("cfg-key");
    key.textContent = c.api_key_set ? "set" : "missing";
    key.className = "v " + (c.api_key_set ? "ok" : "warn");
  } catch (e) {
    $("cfg-model").textContent = "unavailable";
  }
}

async function checkConnection() {
  const btn = $("btn-check");
  const out = $("check-state");
  btn.disabled = true;
  out.className = "check-state";
  out.textContent = "checking…";
  try {
    const res = await fetch("/check", { method: "POST" });
    const r = await res.json();
    out.className = "check-state " + (r.ok ? "ok" : "err");
    out.replaceChildren(el("span", "lead", r.ok ? "OK " : "FAILED "), document.createTextNode(r.message));
  } catch (e) {
    out.className = "check-state err";
    out.textContent = "FAILED — " + e;
  } finally {
    btn.disabled = false;
  }
}

// --- input modes (all converge on the same diagnose pipeline + render) ------
let activeMode = "sample";

function setMode(mode) {
  activeMode = mode;
  document.querySelectorAll(".mode").forEach((b) =>
    b.setAttribute("aria-selected", b.dataset.mode === mode ? "true" : "false")
  );
  document.querySelectorAll(".mode-panel").forEach((p) => {
    p.hidden = p.dataset.panel !== mode;
  });
  $("runbar").hidden = true;
  const out = $("run-state");
  out.className = "run-state";
  out.textContent = "";
  if (mode === "live") {
    updateCorpusWarning();
    probeCorpus($("live-url").value.trim());
  }
}

function setError(message) {
  const out = $("run-state");
  out.className = "run-state err";
  out.textContent = message;
}

function parseArray(text, label) {
  let data;
  try {
    data = JSON.parse(text);
  } catch (e) {
    throw new Error(`invalid JSON in ${label} — ${e.message}`);
  }
  if (!Array.isArray(data) || data.length === 0) {
    throw new Error(`expected a non-empty JSON array in ${label}`);
  }
  return data;
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// Shared busy-state wrapper: only the input differs, the rest is identical.
async function withRun(message, task) {
  const out = $("run-state");
  const bar = $("runbar");
  const btn = $("btn-run");
  out.className = "run-state";
  out.textContent = message;
  btn.disabled = true;
  bar.hidden = false;
  $("results").setAttribute("aria-busy", "true");
  try {
    const data = await task();
    out.textContent = "";
    render(data); // <-- the SAME result/summary cards for every mode
  } catch (e) {
    setError("failed — " + (e.message || e));
  } finally {
    btn.disabled = false;
    bar.hidden = true;
    $("results").removeAttribute("aria-busy");
  }
}

async function run() {
  if (activeMode === "sample") {
    return withRun("diagnosing sample traces…", async () => {
      const traces = JSON.parse(await (await fetch("/sample")).text());
      return postJSON("/diagnose", { traces });
    });
  }

  if (activeMode === "traces") {
    let traces;
    try {
      traces = parseArray($("traces").value, "traces");
    } catch (e) {
      return setError(e.message);
    }
    return withRun(`diagnosing ${traces.length} trace(s)…`, () =>
      postJSON("/diagnose", { traces })
    );
  }

  // live endpoint
  let cases;
  try {
    cases = parseArray($("live-cases").value, "test cases");
  } catch (e) {
    return setError(e.message);
  }
  const url = $("live-url").value.trim();
  if (!url) return setError("enter a RAG endpoint URL");
  const field_mapping = {
    chunks: $("map-chunks").value.trim() || "chunks",
    text: $("map-text").value.trim() || "text",
    score: $("map-score").value.trim() || "score",
    answer: $("map-answer").value.trim() || "answer",
  };
  return withRun(`calling endpoint for ${cases.length} case(s)…`, () =>
    postJSON("/diagnose_live", { endpoint_url: url, field_mapping, test_cases: cases })
  );
}

// --- input wiring -----------------------------------------------------------
async function loadSampleIntoEditor() {
  try {
    $("traces").value = await (await fetch("/sample")).text();
    $("run-state").className = "run-state";
    $("run-state").textContent = "";
  } catch (e) {
    setError("could not load sample");
  }
}

function readFileInto(ev, targetId, after) {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    $(targetId).value = String(reader.result);
    if (after) after();
  };
  reader.readAsText(file);
}
function onFile(ev) { readFileInto(ev, "traces"); }
function onGenFile(ev) { readFileInto(ev, "gen-docs", markGenDocsManual); }

const EXAMPLE_CASES = [
  { question: "How many paid vacation days do full-time employees get?", expected_answer: "20 days per year." },
  { question: "How many days per week can employees work remotely?", expected_answer: "Up to 3 days per week." },
  { question: "What is the CEO's annual salary?", expected_answer: "Not stated in the handbook." },
];

function loadExampleCases() {
  $("live-cases").value = JSON.stringify(EXAMPLE_CASES, null, 2);
}

// --- corpus-match guard (Live mode) -----------------------------------------
// gen-docs MUST be the corpus the endpoint actually retrieves over; a mismatch
// turns every case into a false retrieval_miss. We warn whenever the docs were
// pasted/uploaded (not pulled from the endpoint) and, if the endpoint exposes a
// corpus, nudge the user toward "Use endpoint's documents" — the safe default.
let genDocsFromEndpoint = false;            // true only right after a successful pull
let corpusProbe = { url: null, available: false };

function updateCorpusWarning() {
  const warn = $("corpus-warning");
  const hasDocs = $("gen-docs").value.trim().length > 0;
  if (!hasDocs || genDocsFromEndpoint) {
    warn.hidden = true;
    warn.replaceChildren();
    return;
  }
  warn.replaceChildren(
    document.createTextNode("⚠ "),
    el("strong", null, "These must be the exact documents your endpoint retrieves over."),
    document.createTextNode(" If they differ, every case becomes a false "),
    el("code", null, "retrieval_miss"),
    document.createTextNode(".")
  );
  if (corpusProbe.available) {
    const nudge = el("span", "nudge");
    nudge.append(
      document.createTextNode("This endpoint exposes a corpus — click "),
      el("strong", null, "Use endpoint's documents"),
      document.createTextNode(" to load the real corpus instead of guessing.")
    );
    warn.appendChild(nudge);
  }
  warn.hidden = false;
}

function markGenDocsManual() {
  genDocsFromEndpoint = false;
  updateCorpusWarning();
  probeCorpus($("live-url").value.trim());
}

async function probeCorpus(url) {
  if (!url || corpusProbe.url === url) return; // empty or already probed this URL
  corpusProbe = { url, available: false };
  try {
    const data = await postJSON("/probe_corpus", { endpoint_url: url });
    if ($("live-url").value.trim() === url) {   // ignore stale responses
      corpusProbe = { url, available: !!data.available };
      updateCorpusWarning();
    }
  } catch (e) {
    /* probe is best-effort — leave the base warning in place */
  }
}

async function pullCorpus() {
  const state = $("pull-state");
  state.className = "run-state";
  const url = $("live-url").value.trim();
  if (!url) {
    state.className = "run-state err";
    state.textContent = "enter the RAG endpoint URL first";
    return;
  }
  const btn = $("btn-pull-corpus");
  btn.disabled = true;
  state.textContent = "fetching corpus…";
  try {
    const data = await postJSON("/fetch_corpus", { endpoint_url: url });
    $("gen-docs").value = data.documents;
    genDocsFromEndpoint = true;                  // these are the real corpus
    corpusProbe = { url, available: true };      // and we just proved it exists
    updateCorpusWarning();
    state.textContent = `loaded corpus from ${data.source}`;
  } catch (e) {
    state.className = "run-state err";
    state.textContent = (e.message || String(e)) + " — paste the documents instead";
  } finally {
    btn.disabled = false;
  }
}

async function generateTestSet() {
  const docs = $("gen-docs").value.trim();
  const state = $("gen-state");
  state.className = "run-state";
  if (!docs) {
    state.className = "run-state err";
    state.textContent = "paste some documents first";
    return;
  }
  const n = parseInt($("gen-n").value, 10) || 10;
  const u = parseInt($("gen-u").value, 10) || 0;
  const btn = $("btn-gen");
  btn.disabled = true;
  state.textContent = "generating…";
  try {
    const data = await postJSON("/generate_tests", {
      documents: docs,
      n: n,
      n_unanswerable: u,
    });
    $("live-cases").value = JSON.stringify(data.cases, null, 2);
    const probes = data.cases.filter((c) => c.answerable === false).length;
    state.textContent = `AI-generated ${data.cases.length} cases (${probes} unanswerable) — review/edit below before running`;
  } catch (e) {
    state.className = "run-state err";
    state.textContent = "failed — " + (e.message || e);
  } finally {
    btn.disabled = false;
  }
}

// --- ingest into the demo RAG (the system under test) -----------------------
// This POSTs straight from the browser to the endpoint's /ingest (demo_rag sets
// CORS for it). It changes what the SYSTEM UNDER TEST retrieves over — distinct
// from gen-docs, which only feeds the question generator. After ingesting, we
// pull the new corpus into gen-docs so generation matches what was ingested.
function endpointBase(url) {
  try {
    return new URL(url).origin; // scheme://host:port, regardless of path
  } catch (e) {
    return url.replace(/\/+$/, "");
  }
}

async function ingestDocs() {
  const docs = $("ingest-docs").value.trim();
  const state = $("ingest-state");
  state.className = "run-state";
  const url = $("live-url").value.trim();
  if (!url) {
    state.className = "run-state err";
    state.textContent = "enter the RAG endpoint URL first";
    return;
  }
  if (!docs) {
    state.className = "run-state err";
    state.textContent = "paste or upload documents first";
    return;
  }
  const mode = $("ingest-mode").value;
  const btn = $("btn-ingest");
  btn.disabled = true;
  state.textContent = "ingesting into demo RAG…";
  try {
    const data = await postJSON(`${endpointBase(url)}/ingest`, { documents: docs, mode });
    state.textContent =
      `ingested ${data.chunks_ingested} chunk(s) — endpoint now serves ${data.documents} doc(s). ` +
      "Pulling that corpus into the generator…";
    // The endpoint's corpus just changed; refresh the generator's view of it.
    corpusProbe = { url, available: true };
    await pullCorpus(); // loads the new corpus into gen-docs (server-side, no CORS)
  } catch (e) {
    state.className = "run-state err";
    state.textContent =
      "failed — " + (e.message || e) + " (is the demo RAG running and reachable?)";
  } finally {
    btn.disabled = false;
  }
}
function onIngestFile(ev) { readFileInto(ev, "ingest-docs"); }

// --- boot -------------------------------------------------------------------
$("btn-check").addEventListener("click", checkConnection);
$("btn-load-sample").addEventListener("click", loadSampleIntoEditor);
$("btn-live-example").addEventListener("click", loadExampleCases);
$("btn-gen").addEventListener("click", generateTestSet);
$("btn-pull-corpus").addEventListener("click", pullCorpus);
$("btn-ingest").addEventListener("click", ingestDocs);
$("ingest-file").addEventListener("change", onIngestFile);
$("btn-run").addEventListener("click", run);
$("file").addEventListener("change", onFile);
$("gen-file").addEventListener("change", onGenFile);
$("gen-docs").addEventListener("input", markGenDocsManual);
// URL changed: the docs may no longer match, and the old probe is stale.
$("live-url").addEventListener("input", () => {
  genDocsFromEndpoint = false;
  corpusProbe = { url: null, available: false };
  updateCorpusWarning();
});
$("live-url").addEventListener("change", () => probeCorpus($("live-url").value.trim()));
document.querySelectorAll(".mode").forEach((b) =>
  b.addEventListener("click", () => setMode(b.dataset.mode))
);

// --- theme toggle (in-memory only; no localStorage in this sandbox) ---------
let theme = "dark";
function applyTheme(t) {
  theme = t;
  document.documentElement.dataset.theme = t;
  const btn = $("theme-toggle");
  if (btn) {
    btn.textContent = t === "dark" ? "☽" : "☀"; // ☽ moon on dark, ☀ sun on light
    btn.setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
  }
}
$("theme-toggle").addEventListener("click", () => applyTheme(theme === "dark" ? "light" : "dark"));

// --- top-level views: the diagnose tool vs. the standalone benchmark page ----
// The benchmark result lives on its own full page (not an input tab); the nav
// and hero CTAs swap which view is shown. The masthead stays in both.
function showView(view) {
  const isBench = view === "benchmark";
  $("diagnose-view").hidden = isBench;
  $("benchmark-page").hidden = !isBench;
  document.querySelectorAll(".nav-link[data-nav]").forEach((a) =>
    a.classList.toggle("is-active", a.dataset.nav === view)
  );
}
function showDiagnose() {
  showView("diagnose");
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function showBenchmark() {
  showView("benchmark");
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function scrollToInstrument() {
  showView("diagnose");
  document.getElementById("instrument").scrollIntoView({ behavior: "smooth", block: "start" });
}
$("cta-run").addEventListener("click", scrollToInstrument);
$("cta-benchmark").addEventListener("click", showBenchmark);
document.querySelectorAll("[data-nav]").forEach((a) =>
  a.addEventListener("click", (e) => {
    e.preventDefault();
    if (a.dataset.nav === "benchmark") showBenchmark();
    else showDiagnose();
  })
);

applyTheme("dark");
setMode("sample");
loadConfig();
