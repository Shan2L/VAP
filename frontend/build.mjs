import { readFile } from "node:fs/promises";
import { build } from "esbuild";

const license = async (name) =>
  (await readFile(`node_modules/${name}/LICENSE`, "utf8"))
    .trim()
    .replaceAll("\r\n", "\n");
await build({
  entryPoints: ["src/scene.js"],
  bundle: true,
  format: "esm",
  target: "es2020",
  outfile: "../public/scene.js",
  minify: true,
  legalComments: "none",
  banner: { js: `/*! three.js\n${await license("three")}\n*/` },
  logLevel: "info",
});
