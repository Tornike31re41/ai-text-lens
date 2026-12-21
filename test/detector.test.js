import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import * as ort from "onnxruntime-web/wasm";
import { Tokenizer } from "@huggingface/tokenizers";
import { createDetector, softmax, verdict } from "../src/detector.js";
import { splitSentences, countWords, latinShare } from "../src/sentences.js";

const SAMPLE = `Artificial intelligence has transformed many aspects of modern life. From healthcare to education, AI systems are increasingly used to support decision-making.
However, it is important to consider the ethical implications of these technologies. Ultimately, a balanced approach is essential.
lol my cat knocked my coffee over again this morning and now the whole desk smells like hazelnut, great start to monday.`;

test("sentences cover the whole text, in order", () => {
  const parts = splitSentences(SAMPLE);
  assert.equal(parts.map((p) => p.text).join(""), SAMPLE);
  assert.ok(parts.length >= 4, `expected several sentences, got ${parts.length}`);
  for (const p of parts) assert.equal(SAMPLE.slice(p.start, p.end), p.text);
});

test("tiny fragments merge into a neighbour", () => {
  const parts = splitSentences("Hi. This is a longer sentence that stands alone. Ok.");
  assert.ok(parts.every((p) => countWords(p.text) >= 4));
});

test("latin share flags non-English scripts", () => {
  assert.ok(latinShare("Hello world") > 0.99);
  assert.ok(latinShare("გამარჯობა მსოფლიო") < 0.1);
});

test("softmax and verdict bands", () => {
  const [a, b] = softmax([0, 0]);
  assert.ok(Math.abs(a - 0.5) < 1e-9 && Math.abs(b - 0.5) < 1e-9);
  assert.equal(verdict(0.9).level, "ai");
  assert.equal(verdict(0.6).level, "maybe-ai");
  assert.equal(verdict(0.3).level, "unclear");
  assert.equal(verdict(0.1).level, "human");
});

// Runs the real pipeline (tokenizer + ONNX Runtime) on a stand-in model with the same inputs and outputs
// as the real detector. Needs test/fixtures/ (see README: npm run fixtures).
const fx = new URL("./fixtures/", import.meta.url);
const haveFixtures = existsSync(new URL("tokenizer.json", fx)) && existsSync(new URL("model.onnx", fx));

test("full analysis with ONNX Runtime and the real tokenizer", { skip: !haveFixtures && "no fixtures" }, async () => {
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  const read = (name) => readFileSync(new URL(name, fx));
  const phases = new Set();
  const detector = createDetector({
    ort,
    Tokenizer,
    base: "fixtures/",
    fetchBytes: async (url) => new Uint8Array(read(url.replace("fixtures/", ""))),
    fetchJson: async (url) => JSON.parse(read(url.replace("fixtures/", "")).toString()),
  });

  const long = Array.from({ length: 40 }, (_, i) => `Sentence number ${i} talks about something slightly different, item ${i * 7}.`).join(" ");
  for (const text of [SAMPLE, long]) {
    const r = await detector.analyze(text, (p) => phases.add(p.phase));
    assert.ok(r.overall >= 0 && r.overall <= 1, "overall is a probability");
    assert.equal(r.sentences.map((s) => s.text).join(""), text.replace(/\r\n?/g, "\n"));
    assert.ok(r.sentences.every((s) => s.score === null || (s.score >= 0 && s.score <= 1)));
    assert.ok(r.sentences.filter((s) => s.text.trim()).every((s) => s.score !== null), "every sentence is scored");
    assert.ok(r.warnings.length >= 1);
  }
  const longResult = await detector.analyze(long.repeat(4));
  assert.ok(longResult.chunks > 1, "long text is split into chunks");
  assert.ok(phases.has("download") || phases.has("load"));
  assert.ok(phases.has("analyze"));

  // Short texts get a warning.
  const short = await detector.analyze("This is short.");
  assert.match(short.warnings[0], /short/);

  // Tokenizer adds [CLS] ... [SEP] like the Python tokenizer.
  const tok = new Tokenizer(JSON.parse(read("tokenizer.json")), JSON.parse(read("tokenizer_config.json")));
  const ids = tok.encode("Hello world").ids;
  assert.equal(tok.decode([ids[0]]), "[CLS]");
  assert.equal(tok.decode([ids.at(-1)]), "[SEP]");
});

test("empty text is rejected", async () => {
  const detector = createDetector({ ort, Tokenizer, fetchBytes: async () => new Uint8Array(), fetchJson: async () => ({}) });
  await assert.rejects(detector.analyze("   "), /no text/);
});

test("analyzer keeps every run within the model's limit", async () => {
  const { createAnalyzer } = await import("../src/detector.js");
  const seen = [];
  const backend = {
    id: "fake",
    name: "fake",
    maxTokens: 50,
    chunkTokens: 30,
    note: "fake note",
    load: async () => {},
    countTokens: (t) => (t.match(/\S+/g) || []).length,
    score: async (t) => {
      seen.push(backend.countTokens(t));
      return 0.9;
    },
  };
  const text = "One two three four five. ".repeat(20) + "word ".repeat(300);
  const r = await createAnalyzer(backend).analyze(text);
  assert.ok(seen.every((n) => n <= 46), `a run exceeded the limit: ${Math.max(...seen)}`);
  assert.equal(r.verdict.level, "ai");
  assert.ok(r.chunks > 1);
  assert.ok(r.warnings.includes("fake note"));
  assert.equal(r.mode, "fake");
});

test("mixed signals when the whole looks human but passages look AI-like", async () => {
  const { createAnalyzer } = await import("../src/detector.js");
  const make = (scoreFn) => ({
    id: "fake", name: "fake", maxTokens: 500, chunkTokens: 400, note: "",
    load: async () => {},
    countTokens: (t) => (t.match(/\S+/g) || []).length,
    score: async (t) => scoreFn(t),
  });
  const text = Array.from({ length: 8 }, (_, i) => `Plain human sentence number ${i} about my day.`).join(" ") +
    " It is important to consider the broader implications here. Ultimately a balanced approach is essential for all. Moreover this fosters meaningful growth.";
  const long = (t) => (t.match(/\S+/g) || []).length > 40;
  const aiLike = (t) => /important|balanced|fosters/.test(t);
  const mixed = await createAnalyzer(make((t) => (long(t) ? 0.06 : aiLike(t) ? 0.9 : 0.1))).analyze(text);
  assert.equal(mixed.verdict.level, "mixed");
  assert.match(mixed.warnings[0], /Mixed signals/);

  const human = await createAnalyzer(make(() => 0.06)).analyze(text);
  assert.equal(human.verdict.level, "human");

  const ai = await createAnalyzer(make(() => 0.9)).analyze(text);
  assert.equal(ai.verdict.level, "ai");
});
