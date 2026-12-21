import * as ort from "onnxruntime-web/wasm";
import { Tokenizer } from "@huggingface/tokenizers";
import { createDetector, DEFAULT_BASE, MODEL_INFO, SHORT_TEXT_WORDS } from "./detector.js";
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

const { modelBase } = await chrome.storage.local.get("modelBase"); // only set by the test script
const detector = createDetector({ ort, Tokenizer, fetchBytes, fetchJson, base: modelBase || DEFAULT_BASE });

// ---------- UI ----------

const $ = (id) => document.getElementById(id);
const input = $("input");
const checkBtn = $("check");
const status = $("status");
const bar = $("bar");
const results = $("results");

input.addEventListener("input", updateCount);
checkBtn.addEventListener("click", () => run(input.value));
$("clear").addEventListener("click", () => {
  input.value = "";
  results.hidden = true;
  updateCount();
  input.focus();
});

function updateCount() {
  const n = countWords(input.value);
  $("count").textContent = n ? `${n} words${n < SHORT_TEXT_WORDS ? " · add more text for a reliable result" : ""}` : "";
  checkBtn.disabled = n === 0;
}

function setStatus(text, progress) {
  status.hidden = !text;
  $("status-text").textContent = text || "";
  bar.hidden = progress == null;
  if (progress != null) bar.value = progress;
}

let running = false;
async function run(text) {
  if (running || !text.trim()) return;
  running = true;
  checkBtn.disabled = true;
  results.hidden = true;
  try {
    const report = await detector.analyze(text, (p) => {
      if (p.phase === "tokenizer") setStatus("Preparing the detector…");
      if (p.phase === "download")
        setStatus(`Downloading the detector (one time, ${MODEL_INFO.sizeMB} MB): ${Math.round((100 * p.loaded) / p.total)}%`, p.loaded / p.total);
      if (p.phase === "load") setStatus("Starting the detector…");
      if (p.phase === "analyze") setStatus(`Checking the text… ${p.done}/${p.total}`, p.done / p.total);
    });
    setStatus("");
    show(report);
  } catch (err) {
    console.error(err);
    setStatus(`Something went wrong: ${err.message || err}. Check your internet connection for the first download, then try again.`);
  } finally {
    running = false;
    updateCount();
  }
}

function colorFor(p) {
  // green (human) -> amber -> red (AI)
  const hue = 130 - 130 * Math.min(Math.max(p, 0), 1);
  return `hsla(${hue}, 85%, 50%, 0.28)`;
}

function show(r) {
  const pct = Math.round(r.overall * 100);
  $("score").textContent = `${pct}%`;
  $("verdict").textContent = r.verdict.label;
  $("verdict").className = `verdict ${r.verdict.level}`;
  $("meter-fill").style.width = `${pct}%`;
  $("meter-fill").style.background = colorFor(r.overall).replace("0.28", "1");
  $("summary").textContent =
    `Estimated chance this text was written by AI. ${r.words} words checked` +
    (r.chunks > 1 ? ` in ${r.chunks} parts.` : ".");

  const warn = $("warnings");
  warn.replaceChildren(
    ...r.warnings.map((w) => {
      const li = document.createElement("li");
      li.textContent = w;
      return li;
    }),
  );

  const view = $("highlighted");
  view.replaceChildren(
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
      li.textContent = `${Math.round(s.score * 100)}% · “${s.text.trim().slice(0, 160)}${s.text.trim().length > 160 ? "…" : ""}”`;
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
takePending();
updateCount();
