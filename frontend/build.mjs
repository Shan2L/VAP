import { readFile } from "node:fs/promises";
import { build } from "esbuild";

const licenses = await Promise.all(
  ["react", "react-dom", "scheduler"].map(async (name) =>
    (await readFile(`node_modules/${name}/LICENSE`, "utf8"))
      .trim()
      .replaceAll("\r\n", "\n"),
  ),
);
const notices = [...new Set(licenses)].join("\n\n");
await build({
  entryPoints: ["src/library.tsx"],
  bundle: true,
  format: "esm",
  target: "es2020",
  outfile: "../public/library.js",
  minify: true,
  legalComments: "inline",
  banner: { js: `/*! React, React DOM, Scheduler\n${notices}\n*/` },
  define: { "process.env.NODE_ENV": '"production"' },
  logLevel: "info",
});
