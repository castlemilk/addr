// Bundle the same TypeScript as the property worker and browser for offline checks.
import { createRequire } from "node:module";
import { buildSync } from "esbuild";

export function load(file){
  const bytes=buildSync({entryPoints:[file],platform:"node",format:"cjs",bundle:true,packages:"external",write:false,
    jsx:"automatic",loader:{".css":"empty"}});
  const mod={exports:{}};
  new Function("module","exports","require",bytes.outputFiles[0].text)(mod,mod.exports,createRequire(import.meta.url));
  return mod.exports;
}
