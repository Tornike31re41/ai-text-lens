# AI Text Lens

A browser extension that checks any text for signs of AI writing — **privately, on your own computer** — and shows
*which sentences* look AI-like instead of just giving a yes/no verdict.

Select text on any web page, right-click → **Check selected text for AI writing**, and a side panel shows:

- an overall score: the estimated chance the text was written by AI
- a colour-coded view of the text, sentence by sentence (green = human-like, red = AI-like)
- the three most AI-like sentences
- honest warnings: when the text is too short, not English, or when the result shouldn't be trusted

Two modes:

| | Fast | Accurate |
|---|---|---|
| Model | Ettin 68M | Desklib AI Text Detector (DeBERTa-v3-large) |
| Download (once) | 77 MB | about 1.7 GB |
| Runs on | any computer (WebAssembly) | graphics card (WebGPU) |
| Best for | quick checks | a second opinion, paraphrased or "humanized" AI text |

Works in Chrome, Edge, Brave and other Chromium browsers (version 116+). Accurate mode needs WebGPU and a graphics card;
if it can't run, the extension says why and stays in Fast mode.

## Why

AI detectors are now used to judge students' work, but most of them are closed boxes that upload your text to a server
and return one number. They also make mistakes: studies have found they wrongly flag writing by non-native English
speakers far more often. AI Text Lens tries to do this more fairly:

- **Private:** the detector model runs inside the browser with WebAssembly. Text never leaves your computer.
- **Explainable:** sentence highlighting shows *where* the model sees AI-like writing, so a person can look closer.
- **Honest:** every result says what the score means, how often it's wrong, and that it is never proof.
- **Open source:** the code and the model are both open.

## How it works

1. **Fast mode** uses **Ettin 68M**, an open-source encoder from Johns Hopkins University fine-tuned to tell human from
   AI-written English text ([Deckard618/textdet](https://huggingface.co/Deckard618/textdet), MIT license, 77 MB). Text
   is tokenized with [Tokenizers.js](https://github.com/huggingface/tokenizers.js) and run through
   [ONNX Runtime Web](https://onnxruntime.ai/) (WebAssembly).
2. **Accurate mode** uses the **Desklib AI Text Detector v1.01** (DeBERTa-v3-large, MIT license), which led the
   [RAID benchmark](https://raid-bench.xyz/leaderboard) for AI-text detection when it was released. It runs with
   [Transformers.js](https://github.com/huggingface/transformers.js) on WebGPU, using the ONNX export
   [GabeuxDev/ai-text-detector-v1.01-onnx](https://huggingface.co/GabeuxDev/ai-text-detector-v1.01-onnx). Its code is
   loaded only when you switch to Accurate mode.
3. Each model is downloaded once and cached; after that, checks work offline. Model versions are pinned.
4. **Overall score:** the text is split into chunks the model can read whole (about 400 tokens in Fast mode, 600 in
   Accurate mode); each chunk is scored and the results are averaged, weighted by length.
5. **Sentence scores:** each sentence is scored together with its neighbours (for context), so the panel can colour the text.
6. Fast mode is calibrated so that a 50% score wrongly flags about 5% of human-written texts.

```
right-click → background.js (service worker) → side panel
                                                 ├─ sentences.js   split text into sentences
                                                 ├─ detector.js    analysis + Fast mode (ONNX Runtime, WebAssembly)
                                                 ├─ accurate.js    Accurate mode (Transformers.js, WebGPU)
                                                 └─ sidepanel.js   UI, download progress, highlighting
```

## Install (from source)

```bash
git clone https://github.com/Tornike31re41/ai-text-lens.git
cd ai-text-lens
npm install
npm run build
```

Then open `chrome://extensions` (or `edge://extensions`), turn on **Developer mode**, click **Load unpacked** and pick the
`dist` folder.

## Tests

```bash
npm test
```

Unit tests cover sentence splitting, scoring and verdicts. The full-pipeline test (real tokenizer + ONNX Runtime on a
small stand-in model) runs when `test/fixtures/` contains `tokenizer.json`, `tokenizer_config.json` (from the model
repository) and a `model.onnx` built with `python3 scripts/make_test_model.py`.

## Limitations

- English only.
- Short texts (under ~80 words) are unreliable.
- Paraphrased, "humanized" or heavily edited AI text is often missed, especially in Fast mode.
- Accurate mode needs a graphics card with WebGPU and several GB of memory.
- Single-sentence scores are much less reliable than the overall score.
- No detector is accurate enough to prove someone used AI. Use results to start a conversation, not to accuse.

## Built with AI assistance

This project was built for ForgeHacks December 2026 with help from Claude (Anthropic) as a coding assistant, which the
event rules allow.

## License

MIT for this code. See [NOTICE.md](NOTICE.md) for the model and libraries.
