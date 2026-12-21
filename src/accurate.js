// Accurate mode: Desklib AI Text Detector v1.01 (DeBERTa-v3-large, MIT license), which led the RAID benchmark
// for AI-text detection when it was released. Runs with Transformers.js on the computer's graphics card (WebGPU).
// ONNX export: GabeuxDev/ai-text-detector-v1.01-onnx (fp32, ~1.7 GB, one-time download, cached by the browser).
//
// This file is loaded only when the user switches to Accurate mode, so Fast mode stays small.

import { env, pipeline } from "@huggingface/transformers";

export const ACCURATE_MODEL = {
  id: "GabeuxDev/ai-text-detector-v1.01-onnx",
  revision: "1017cdcc0fa315991a32c5a0eb7e1f8c5e74bf34", // pinned
  sizeMB: 1750,
  maxTokens: 768,
};

/** Is WebGPU usable here? Returns { ok, reason }. */
export async function checkWebGPU() {
  if (!globalThis.navigator?.gpu) return { ok: false, reason: "This browser doesn't support WebGPU." };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return { ok: false, reason: "No compatible graphics card was found." };
    return { ok: true };
  } catch (err) {
    return { ok: false, reason: `WebGPU failed to start (${err.message || err}).` };
  }
}

/**
 * options = {
 *   wasmBase,  // folder URL holding ONNX Runtime's .mjs/.wasm files (inside the extension)
 *   device,    // "webgpu" (default); tests use "wasm"
 *   host,      // model host (default Hugging Face); tests point this at a local server
 * }
 */
export function createAccurateBackend({ wasmBase, device = "webgpu", host } = {}) {
  // Extensions may not load code from other sites, so ONNX Runtime's files come from inside the extension.
  env.allowLocalModels = false;
  env.useWasmCache = false;
  env.backends.onnx.wasm.wasmPaths = {
    mjs: wasmBase + "ort-wasm-simd-threaded.asyncify.mjs",
    wasm: wasmBase + "ort-wasm-simd-threaded.asyncify.wasm",
  };
  env.backends.onnx.wasm.numThreads = 1;
  if (host) env.remoteHost = host;

  let ready;
  let classifier;

  function load(onPhase = () => {}) {
    ready ??= (async () => {
      onPhase({ phase: "tokenizer" });
      const files = new Map();
      classifier = await pipeline("text-classification", ACCURATE_MODEL.id, {
        revision: ACCURATE_MODEL.revision,
        dtype: "fp32",
        device,
        progress_callback: (p) => {
          if (p.status === "progress" && p.total) {
            files.set(p.file, p);
            let loaded = 0;
            let total = 0;
            for (const f of files.values()) {
              loaded += f.loaded;
              total += f.total;
            }
            onPhase({ phase: "download", loaded, total: Math.max(total, ACCURATE_MODEL.sizeMB * 1e6), sizeMB: ACCURATE_MODEL.sizeMB });
          } else if (p.status === "done" && /onnx_data|\.onnx$/.test(p.file || "")) {
            onPhase({ phase: "load" });
          }
        },
      });
      onPhase({ phase: "load" });
    })();
    ready.catch(() => (ready = undefined));
    return ready;
  }

  function countTokens(text) {
    return classifier.tokenizer.encode(text, { add_special_tokens: false }).length;
  }

  async function score(text) {
    const out = await classifier(text, { top_k: null });
    const list = Array.isArray(out[0]) ? out[0] : out;
    const ai = list.find((r) => /^ai$/i.test(r.label)) ?? list[0];
    return ai.score;
  }

  return {
    id: "accurate",
    name: "Accurate mode (Desklib DeBERTa-v3-large)",
    maxTokens: ACCURATE_MODEL.maxTokens,
    chunkTokens: 600,
    note: "Accurate mode uses a much larger model that is harder to fool, but no detector catches every AI text, and it can still wrongly flag human writing.",
    load,
    countTokens,
    score,
  };
}
