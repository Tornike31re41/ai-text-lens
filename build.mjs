// Builds the extension into dist/ (load that folder in chrome://extensions).
import { build } from "esbuild";
import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";

rmSync("dist", { recursive: true, force: true });
mkdirSync("dist/lib", { recursive: true });

cpSync("static", "dist", { recursive: true });
// Fast mode's ONNX Runtime files.
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
  cpSync(`node_modules/onnxruntime-web/dist/${f}`, `dist/lib/${f}`);
}
// Accurate mode uses the ONNX Runtime version that Transformers.js ships with (WebGPU build).
mkdirSync("dist/lib/tjs", { recursive: true });
const tjsOrt = "node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist";
for (const f of ["ort-wasm-simd-threaded.asyncify.wasm", "ort-wasm-simd-threaded.asyncify.mjs"]) {
  cpSync(existsSync(`${tjsOrt}/${f}`) ? `${tjsOrt}/${f}` : `node_modules/onnxruntime-web/dist/${f}`, `dist/lib/tjs/${f}`);
}
cpSync("LICENSE", "dist/LICENSE");
cpSync("NOTICE.md", "dist/NOTICE.md");

await build({
  entryPoints: ["src/sidepanel.js"],
  bundle: true,
  format: "esm",
  target: "chrome116",
  minify: true,
  splitting: true, // Accurate mode's code is a separate file, loaded only when used
  outdir: "dist",
  chunkNames: "lib/chunks/[name]-[hash]",
  logLevel: "info",
});
