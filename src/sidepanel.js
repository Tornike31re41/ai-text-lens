import * as ort from "onnxruntime-web/wasm";
import { Tokenizer } from "@huggingface/tokenizers";
import { createAnalyzer, createFastBackend, DEFAULT_BASE, MODEL_INFO, SHORT_TEXT_WORDS } from "./detector.js";
import { countWords } from "./sentences.js";

// ONNX Runtime's WebAssembly files ship inside the extension (extensions may not load remote code).
ort.env.wasm.wasmPaths = chrome.runtime.getURL("lib/");
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

const CACHE = "ai-text-lens-model-v1";

async function fetchBytes(url, onProgress) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (HTTP ${res.status})`);
  const total = Number(res.headers.get("content-length")) || MODEL_INFO.sizeMB * 1e6;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const p of parts) {
    bytes.set(p, offset);
    offset += p.length;
  }
  await cache.put(url, new Response(bytes));
  return bytes;
}

async function fetchJson(url) {
  const bytes = await fetchBytes(url, () => {});
  return JSON.parse(new TextDecoder().decode(bytes));
}

// Test-only overrides (set by the automated test, never by users).
const testConfig = await chrome.storage.local.get(["modelBase", "accurateHost", "accurateDevice"]);

const analyzers = {
  fast: createAnalyzer(createFastBackend({ ort, Tokenizer, fetchBytes, fetchJson, base: testConfig.modelBase || DEFAULT_BASE })),
  accurate: null, // created on first use, so its 1.7 GB model and libraries load only if wanted
};

async function getAnalyzer(mode) {
  if (mode === "fast") return analyzers.fast;
  if (!analyzers.accurate) {
    const { createAccurateBackend } = await import("./accurate.js");
    analyzers.accurate = createAnalyzer(
      createAccurateBackend({
        wasmBase: chrome.runtime.getURL("lib/tjs/"),
        device: testConfig.accurateDevice || "webgpu",
        host: testConfig.accurateHost,
      }),
    );
  }
  return analyzers.accurate;
}

// ---------- UI ----------

const $ = (id) => document.getElementById(id);
const input = $("input");
const checkBtn = $("check");
const status = $("status");
const bar = $("bar");
const results = $("results");
const modeButtons = document.querySelectorAll("[data-mode]");

let mode = (await chrome.storage.local.get("mode")).mode || "fast";
let running = false;

input.addEventListener("input", updateCount);
checkBtn.addEventListener("click", () => run(input.value));
$("clear").addEventListener("click", () => {
  input.value = "";
  results.hidden = true;
  updateCount();
  input.focus();
});
for (const b of modeButtons) b.addEventListener("click", () => setMode(b.dataset.mode));

async function setMode(next, { save = true } = {}) {
  if (next === "accurate" && !testConfig.accurateDevice) {
    const { checkWebGPU } = await import("./accurate.js");
    const gpu = await checkWebGPU();
    if (!gpu.ok) {
      $("mode-help").textContent = `Accurate mode can't run here: ${gpu.reason} It needs Chrome or Edge with WebGPU and a graphics card. Using Fast mode.`;
      next = "fast";
    }
  }
  mode = next;
  for (const b of modeButtons) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  if (mode === "accurate") {
    $("mode-help").textContent =
      "Accurate: a much bigger model that is harder to fool. First use downloads about 1.7 GB, needs a graphics card, and uses several GB of memory.";
  } else if (!$("mode-help").textContent.startsWith("Accurate mode can't")) {
    $("mode-help").textContent = "Fast: small 77 MB model that works on any computer, but misses more AI text.";
  }
  if (save) await chrome.storage.local.set({ mode });
}

function updateCount() {
  const n = countWords(input.value);
  $("count").textContent = n ? `${n} words${n < SHORT_TEXT_WORDS ? " · add more text for a reliable result" : ""}` : "";
  checkBtn.disabled = n === 0 || running;
}

function setStatus(text, progress) {
  status.hidden = !text;
  $("status-text").textContent = text || "";
  bar.hidden = progress == null;
  if (progress != null) bar.value = progress;
}

const mb = (bytes) => Math.round(bytes / 1e6).toLocaleString();

async function run(text) {
  if (running || !text.trim()) return;
  running = true;
  checkBtn.disabled = true;
  for (const b of modeButtons) b.disabled = true;
  results.hidden = true;
  try {
    const analyzer = await getAnalyzer(mode);
    const report = await analyzer.analyze(text, (p) => {
      if (p.phase === "tokenizer") setStatus("Preparing the detector…");
      if (p.phase === "download")
        setStatus(`Downloading the detector (one time): ${mb(p.loaded)} of ${mb(p.total)} MB`, p.loaded / p.total);
      if (p.phase === "load") setStatus(mode === "accurate" ? "Starting the detector on your graphics card… (can take a minute)" : "Starting the detector…");
      if (p.phase === "analyze") setStatus(`Checking the text… ${p.done}/${p.total}`, p.done / p.total);
    });
    setStatus("");
    show(report);
  } catch (err) {
    console.error(err);
    const hint =
      mode === "accurate"
        ? " If your computer ran out of memory, close other tabs or switch to Fast mode."
        : " Check your internet connection for the first download, then try again.";
    setStatus(`Something went wrong: ${err.message || err}.${hint}`);
  } finally {
    running = false;
    for (const b of modeButtons) b.disabled = false;
    updateCount();
  }
}

function colorFor(p, alpha = 0.28) {
  // green (human) -> amber -> red (AI)
  const hue = 130 - 130 * Math.min(Math.max(p, 0), 1);
  return `hsla(${hue}, 85%, 50%, ${alpha})`;
}

function show(r) {
  const pct = Math.round(r.overall * 100);
  $("score").textContent = `${pct}%`;
  $("verdict").textContent = r.verdict.label;
  $("verdict").className = `verdict ${r.verdict.level}`;
  $("meter-fill").style.width = `${pct}%`;
  $("meter-fill").style.background = r.verdict.level === "mixed" ? "#d9822b" : colorFor(r.overall, 1);
  $("summary").textContent =
    (r.verdict.level === "mixed" ? `${r.flagged} passages look AI-like. ` : "") +
    `Estimated chance the whole text was written by AI. ${r.words} words checked` +
    (r.chunks > 1 ? ` in ${r.chunks} parts` : "") +
    ` with ${r.modelName}.`;

  $("warnings").replaceChildren(
    ...r.warnings.map((w) => {
      const li = document.createElement("li");
      li.textContent = w;
      return li;
    }),
  );

  $("highlighted").replaceChildren(
    ...r.sentences.map((s) => {
      const span = document.createElement("span");
      span.textContent = s.text;
      if (s.score != null && s.text.trim()) {
        span.style.background = colorFor(s.score);
        span.title = `${Math.round(s.score * 100)}% AI-like`;
        span.className = "sentence";
      }
      return span;
    }),
  );

  const top = r.sentences
    .filter((s) => s.score != null && s.text.trim().split(/\s+/).length >= 6)
    .sort((a, b) => b.score - a.score)
    .slice(0, 3);
  $("top").replaceChildren(
    ...top.map((s) => {
      const li = document.createElement("li");
      const t = s.text.trim();
      li.textContent = `${Math.round(s.score * 100)}% · “${t.slice(0, 160)}${t.length > 160 ? "…" : ""}”`;
      return li;
    }),
  );
  $("top-wrap").hidden = top.length === 0;

  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Text sent from the right-click menu arrives through session storage.
let lastPending = 0;
async function takePending() {
  const { pending } = await chrome.storage.session.get("pending");
  if (!pending?.text || pending.at === lastPending) return;
  lastPending = pending.at;
  await chrome.storage.session.remove("pending");
  input.value = pending.text;
  updateCount();
  run(pending.text);
}
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "session" && changes.pending?.newValue) takePending();
});

await setMode(mode, { save: false });
takePending();
updateCount();
