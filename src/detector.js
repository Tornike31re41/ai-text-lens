// Runs AI-text detection entirely on the user's computer.
//
// The analysis (chunking, sentence scores, warnings) is shared; the model is a "backend":
//   - Fast mode:     Ettin 68M (Deckard618/textdet, MIT, 77 MB int8), ONNX Runtime WebAssembly. Works everywhere.
//   - Accurate mode: Desklib DeBERTa-v3-large (MIT, ~1.7 GB), Transformers.js on WebGPU. See accurate.js.
//
// backend = {
//   id, name, maxTokens, chunkTokens, note,
//   load(onPhase) -> Promise,          // download + start the model (cached by the browser)
//   countTokens(text) -> number,       // tokens without special tokens
//   score(text) -> Promise<number>,    // probability 0..1 that the text is AI-generated
// }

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
const MAX_SENTENCE_RUNS = 60;
const FLAG_AT = 0.7; // a passage scoring at least this counts as "strongly AI-like" // above this, sentences are scored in groups to stay fast

/** Fast mode: small model on ONNX Runtime WebAssembly. */
export function createFastBackend(deps) {
  const base = deps.base || DEFAULT_BASE;
  let ready;
  let model;

  function load(onPhase = () => {}) {
    ready ??= (async () => {
      onPhase({ phase: "tokenizer" });
      const [json, config] = await Promise.all([
        deps.fetchJson(base + "tokenizer.json"),
        deps.fetchJson(base + "tokenizer_config.json").catch(() => ({})),
      ]);
      const tokenizer = new deps.Tokenizer(json, config);
      const bytes = await deps.fetchBytes(base + "model.onnx", (loaded, total) =>
        onPhase({ phase: "download", loaded, total, sizeMB: MODEL_INFO.sizeMB }),
      );
      onPhase({ phase: "load" });
      const session = await deps.ort.InferenceSession.create(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      model = { tokenizer, session };
    })();
    ready.catch(() => (ready = undefined)); // allow a retry after a failed download
    return ready;
  }

  /** Token ids like Python's tokenizer(text, truncation=True, max_length=max). */
  function encode(text, max = MODEL_INFO.maxTokens) {
    const ids = model.tokenizer.encode(text).ids;
    if (ids.length <= max) return ids;
    const body = model.tokenizer.encode(text, { add_special_tokens: false }).ids;
    const specials = ids.length - body.length;
    let start = 0;
    while (start < specials && !body.every((id, i) => ids[start + i] === id)) start++;
    return [...ids.slice(0, start), ...body.slice(0, Math.max(max - specials, 0)), ...ids.slice(start + body.length)];
  }

  async function score(text) {
    const ids = encode(text);
    const n = ids.length;
    const inputs = {
      input_ids: BigInt64Array.from(ids, (id) => BigInt(id)),
      attention_mask: new BigInt64Array(n).fill(1n),
      token_type_ids: new BigInt64Array(n),
    };
    const feeds = {};
    for (const name of model.session.inputNames) {
      if (!inputs[name]) throw new Error(`Unsupported model input "${name}"`);
      feeds[name] = new deps.ort.Tensor("int64", inputs[name], [1, n]);
    }
    const out = await model.session.run(feeds);
    const logits = Array.from(out[model.session.outputNames[0]].data, Number);
    return softmax(logits)[1];
  }

  return {
    id: "fast",
    name: "Fast mode (Ettin 68M)",
    maxTokens: MODEL_INFO.maxTokens,
    chunkTokens: 400,
    note: "Fast mode uses a small model. It is calibrated so a 50% score wrongly flags about 5 in 100 human texts, and it often misses AI text that was paraphrased or run through a \"humanizer\". Try Accurate mode for a second opinion.",
    load,
    countTokens: (text) => model.tokenizer.encode(text, { add_special_tokens: false }).ids.length,
    score,
  };
}

/** Shared analysis on top of any backend. */
export function createAnalyzer(backend) {
  /** Shortens text until it fits the model, so nothing is silently cut in the middle of a run. */
  function fit(text) {
    const limit = backend.maxTokens - 4;
    let n = backend.countTokens(text);
    while (n > limit) {
      text = text.slice(0, Math.floor(text.length * (limit / n) * 0.95));
      n = backend.countTokens(text);
    }
    return text;
  }

  /**
   * Full analysis: an overall score plus one score per sentence.
   * onPhase receives { phase: "tokenizer" | "download" | "load" | "analyze", ... } for progress UI.
   */
  async function analyze(text, onPhase = () => {}) {
    const clean = text.replace(/\r\n?/g, "\n");
    if (!clean.trim()) throw new Error("There is no text to check.");
    await backend.load(onPhase);
    const words = countWords(clean);
    const sentences = splitSentences(clean);

    // Group sentences into chunks the model can read whole.
    const lengths = sentences.map((s) => backend.countTokens(s.text));
    const chunks = [];
    let current = null;
    sentences.forEach((s, i) => {
      if (!current || current.tokens + lengths[i] > backend.chunkTokens) {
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

    const join = (from, to) => fit(sentences.slice(from, to + 1).map((s) => s.text).join("").trim());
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
      const p = await backend.score(join(c.from, c.to));
      weighted += p * Math.max(c.tokens, 1);
      weight += Math.max(c.tokens, 1);
      await tick();
    }
    const overall = weighted / weight;

    const perSentence = new Array(sentences.length).fill(null);
    for (const g of groups) {
      const p = await backend.score(join(g.from, g.to));
      for (const i of g.own) perSentence[i] = p;
      await tick();
    }

    // Mixed signals: the whole text reads as human, but several passages look strongly AI-like.
    // (Common with "humanized" AI text, or human writing with AI-written parts pasted in.)
    const flagged = sentences.filter((s, i) => perSentence[i] != null && perSentence[i] >= FLAG_AT && countWords(s.text) >= 4);
    const flaggedWords = flagged.reduce((n, s) => n + countWords(s.text), 0);
    const mixed = overall < 0.5 && (flagged.length >= 3 || flaggedWords >= 0.25 * words);

    const warnings = [];
    if (mixed) {
      warnings.push(
        `Mixed signals: the text as a whole looks human (${Math.round(overall * 100)}%), but ${flagged.length} ${flagged.length === 1 ? "passage looks" : "passages look"} strongly AI-like (listed below). This can happen when AI text is edited or "humanized", or when only parts were written with AI. Read those parts closely.`,
      );
    }
    if (words < SHORT_TEXT_WORDS) {
      warnings.push(`This text is short (${words} words). Results under ${SHORT_TEXT_WORDS} words are much less reliable.`);
    }
    if (latinShare(clean) < 0.8) {
      warnings.push("This text doesn't look like English. The models were only trained on English, so the score may be meaningless.");
    }
    if (backend.note) warnings.push(backend.note);
    warnings.push(
      "Detectors make mistakes. Simple or formal writing, and writing by people for whom English is a second language, is flagged as AI more often. Never treat this score as proof.",
    );

    return {
      overall,
      verdict: mixed ? { level: "mixed", label: "Mixed signals" } : verdict(overall),
      flagged: flagged.length,
      words,
      sentences: sentences.map((s, i) => ({ ...s, score: perSentence[i] })),
      chunks: chunks.length,
      warnings,
      mode: backend.id,
      modelName: backend.name,
    };
  }

  return { analyze, backend };
}

/** Fast-mode analyzer (kept for tests and simple use). */
export function createDetector(deps) {
  return createAnalyzer(createFastBackend(deps));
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
