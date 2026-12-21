// Runs the AI-text detector entirely on the user's computer.
//
// Model: Ettin 68M fine-tuned to tell human from AI-written English text
// (Deckard618/textdet on Hugging Face, MIT license, 77 MB int8 ONNX).
// The model and tokenizer are downloaded once, then cached by the browser.

import { countWords, latinShare, splitSentences } from "./sentences.js";

const REVISION = "8b677e1bd3bc6421ae710352cda13ca65502147b"; // pinned, so the model can't change under us
export const DEFAULT_BASE = `https://huggingface.co/Deckard618/textdet/resolve/${REVISION}/ettin-68m/`;

export const MODEL_INFO = {
  name: "Ettin 68M AI-text detector",
  sizeMB: 77,
  maxTokens: 512,
  // From the model card: the output is calibrated so a 50% score flags about 5% of human texts.
  falsePositiveAt50: 0.05,
};

export const SHORT_TEXT_WORDS = 80;
const CHUNK_TOKENS = 400; // long texts are scored in chunks of about this many tokens
const MAX_SENTENCE_RUNS = 60; // above this, sentences are scored in groups to stay fast

/**
 * deps = {
 *   ort,                    // onnxruntime-web (or -node in tests)
 *   Tokenizer,              // from @huggingface/tokenizers
 *   fetchBytes(url, onProgress) -> ArrayBuffer | Uint8Array,
 *   fetchJson(url) -> object,
 *   base                    // folder URL with model.onnx, tokenizer.json, tokenizer_config.json
 * }
 */
export function createDetector(deps) {
  const base = deps.base || DEFAULT_BASE;
  let ready;

  function load(onPhase = () => {}) {
    ready ??= (async () => {
      onPhase({ phase: "tokenizer" });
      const [json, config] = await Promise.all([
        deps.fetchJson(base + "tokenizer.json"),
        deps.fetchJson(base + "tokenizer_config.json").catch(() => ({})),
      ]);
      const tokenizer = new deps.Tokenizer(json, config);
      const bytes = await deps.fetchBytes(base + "model.onnx", (loaded, total) =>
        onPhase({ phase: "download", loaded, total }),
      );
      onPhase({ phase: "load" });
      const session = await deps.ort.InferenceSession.create(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      return { tokenizer, session };
    })();
    ready.catch(() => (ready = undefined)); // allow a retry after a failed download
    return ready;
  }

  /** Token ids like Python's tokenizer(text, truncation=True, max_length=max). */
  function encode(tokenizer, text, max = MODEL_INFO.maxTokens) {
    const ids = tokenizer.encode(text).ids;
    if (ids.length <= max) return ids;
    const body = tokenizer.encode(text, { add_special_tokens: false }).ids;
    const specials = ids.length - body.length;
    let start = 0;
    while (start < specials && !body.every((id, i) => ids[start + i] === id)) start++;
    return [...ids.slice(0, start), ...body.slice(0, Math.max(max - specials, 0)), ...ids.slice(start + body.length)];
  }

  function bodyLength(tokenizer, text) {
    return tokenizer.encode(text, { add_special_tokens: false }).ids.length;
  }

  /** Probability (0..1) that a piece of text is AI-generated. */
  async function score({ tokenizer, session }, text) {
    const ids = encode(tokenizer, text);
    const n = ids.length;
    const inputs = {
      input_ids: BigInt64Array.from(ids, (id) => BigInt(id)),
      attention_mask: new BigInt64Array(n).fill(1n),
      token_type_ids: new BigInt64Array(n),
    };
    const feeds = {};
    for (const name of session.inputNames) {
      if (!inputs[name]) throw new Error(`Unsupported model input "${name}"`);
      feeds[name] = new deps.ort.Tensor("int64", inputs[name], [1, n]);
    }
    const out = await session.run(feeds);
    const logits = Array.from(out[session.outputNames[0]].data, Number);
    return softmax(logits)[1];
  }

  /**
   * Full analysis: an overall score plus one score per sentence.
   * onPhase receives { phase: "download" | "load" | "analyze", ... } for progress UI.
   */
  async function analyze(text, onPhase = () => {}) {
    const clean = text.replace(/\r\n?/g, "\n");
    if (!clean.trim()) throw new Error("There is no text to check.");
    const model = await load(onPhase);
    const words = countWords(clean);
    const sentences = splitSentences(clean);

    // Group sentences into chunks the model can read whole (it stops at 512 tokens).
    const lengths = sentences.map((s) => bodyLength(model.tokenizer, s.text));
    const chunks = [];
    let current = null;
    sentences.forEach((s, i) => {
      if (!current || current.tokens + lengths[i] > CHUNK_TOKENS) {
        current = { from: i, to: i, tokens: 0 };
        chunks.push(current);
      }
      current.to = i;
      current.tokens += lengths[i];
    });

    // Sentence-level: each sentence is scored together with its neighbours for context.
    const groups = [];
    if (sentences.length <= MAX_SENTENCE_RUNS) {
      sentences.forEach((_, i) => groups.push({ from: Math.max(0, i - 1), to: Math.min(sentences.length - 1, i + 1), own: [i] }));
    } else {
      for (let i = 0; i < sentences.length; i += 3) {
        const to = Math.min(sentences.length - 1, i + 2);
        groups.push({ from: i, to, own: Array.from({ length: to - i + 1 }, (_, k) => i + k) });
      }
    }

    const join = (from, to) => sentences.slice(from, to + 1).map((s) => s.text).join("").trim();
    const total = chunks.length + groups.length;
    let done = 0;
    const tick = async () => {
      done++;
      onPhase({ phase: "analyze", done, total });
      await new Promise((r) => setTimeout(r, 0)); // let the panel repaint between runs
    };

    let weighted = 0;
    let weight = 0;
    for (const c of chunks) {
      const p = await score(model, join(c.from, c.to));
      weighted += p * Math.max(c.tokens, 1);
      weight += Math.max(c.tokens, 1);
      await tick();
    }
    const overall = weighted / weight;

    const perSentence = new Array(sentences.length).fill(null);
    for (const g of groups) {
      const p = await score(model, join(g.from, g.to));
      for (const i of g.own) perSentence[i] = p;
      await tick();
    }

    const warnings = [];
    if (words < SHORT_TEXT_WORDS) {
      warnings.push(`This text is short (${words} words). Results under ${SHORT_TEXT_WORDS} words are much less reliable.`);
    }
    if (latinShare(clean) < 0.8) {
      warnings.push("This text doesn't look like English. The model was only trained on English, so the score may be meaningless.");
    }
    warnings.push(
      "Detectors make mistakes. Simple or formal writing, and writing by people for whom English is a second language, is flagged as AI more often. Never treat this score as proof.",
    );

    return {
      overall,
      verdict: verdict(overall),
      words,
      sentences: sentences.map((s, i) => ({ ...s, score: perSentence[i] })),
      chunks: chunks.length,
      warnings,
    };
  }

  return { load, analyze, isLoaded: () => !!ready };
}

export function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export function verdict(p) {
  if (p >= 0.75) return { level: "ai", label: "Looks AI-generated" };
  if (p >= 0.5) return { level: "maybe-ai", label: "Possibly AI-generated" };
  if (p >= 0.25) return { level: "unclear", label: "Unclear, leans human" };
  return { level: "human", label: "Looks human-written" };
}
