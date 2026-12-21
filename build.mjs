// Builds the extension into dist/ (load that folder in chrome://extensions).
import { build } from "esbuild";
import { cpSync, mkdirSync, rmSync } from "node:fs";

rmSync("dist", { recursive: true, force: true });
mkdirSync("dist/lib", { recursive: true });

cpSync("static", "dist", { recursive: true });
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
  cpSync(`node_modules/onnxruntime-web/dist/${f}`, `dist/lib/${f}`);
}
cpSync("LICENSE", "dist/LICENSE");
cpSync("NOTICE.md", "dist/NOTICE.md");

await build({
  entryPoints: ["src/sidepanel.js"],
  bundle: true,
  format: "esm",
  target: "chrome116",
  minify: true,
  outfile: "dist/sidepanel.js",
  logLevel: "info",
});
