// The design in docs/design/daylight stays complete: words and an example for each part, every screen renders,
// each picture exists, and its text is readable on the colours the app uses today.
import assert from "node:assert/strict";
import { existsSync,mkdtempSync,readFileSync,rmSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { build } from "esbuild";
import { guide,here,pictures,root,settings } from "../docs/design/daylight/build.mjs";
import { appColours,low,tokens } from "../docs/design/daylight/tokens.mjs";

assert.equal(low,0,"Text and edges keep their contrast in both themes");
const names=new Set(tokens.color.tokens.map(token=>token.name));
for (const name of Object.keys(appColours.day).filter(name=>name!=="building" && name!=="building-edge"))
  assert(names.has(name),"The design has the app's colour "+name);
assert(tokens.color.tokens.filter(token=>token.shared).length>15,"Shared colours are read from the app");

// Keep the bundle inside the repo so that it finds React.
const dir=mkdtempSync(join(root,"node_modules/.daylight-"));
try {
  await build({ ...settings,platform:"node",format:"esm",packages:"external",outdir:dir,outExtension:{ ".js":".mjs" },
    stdin:{ resolveDir:here,loader:"jsx",contents:`
      export { Parts } from "./parts/page.jsx"; export * as examples from "./parts/examples.jsx"; export * as parts from "./parts/index.jsx";
      export { App } from "./screens/app.jsx"; export { ALL } from "./screens/every.jsx"; export { renderToStaticMarkup } from "react-dom/server";
      export { createElement } from "react";` } });
  globalThis.location={ hash:"" };
  const { Parts,examples,parts,App,ALL,renderToStaticMarkup:render,createElement }=await import(pathToFileURL(join(dir,"stdin.mjs")));
  const files=new Set(pictures().map(([to,from])=>{ assert(existsSync(from),"Picture exists: "+from);return "img/"+to; }));
  const check=(html,where)=>{ for (const [,src] of html.matchAll(/(?:src|href)="(img\/[^"]+)"/g)) assert(files.has(src),where+" has its picture "+src); };

  const listed=guide().flatMap(group=>group.parts);
  assert.equal(new Set(listed.map(part=>part.name)).size,listed.length,"Each part is described once");
  for (const { name,text } of listed) {
    assert(parts[name] && examples[name+"Example"],name+" has a part and an example");
    assert(text.length>40,name+" says what it is for");
  }
  assert.equal(Object.keys(examples).length,listed.length,"No example is left without words");
  check(render(createElement(Parts)),"The parts page");

  const routes=new Set(["front","home/a","home/b","home/c",...ALL.flatMap(([,features])=>features.map(([,route])=>route))]);
  const front=render(createElement(App));
  for (const route of routes) {
    location.hash="#"+route;
    const html=render(createElement(App));
    assert.equal(html.match(/<h1/g)?.length,1,route+" has one title");
    assert(route==="front" || html!==front,route+" opens its own screen");
    check(html,route);
  }
  // Figures that rest on private snapshots stay out of the public repo.
  const source=["above.jsx","facts.js","front.jsx","places.jsx","property.jsx","sites.jsx"].map(file=>readFileSync(join(here,"screens",file),"utf8")).join("\n");
  assert(!/1% flood study',value|flood study',value|Study only',value/.test(source),"No flood study reading is shown");
  console.log(`Daylight design: ${listed.length} parts and ${routes.size} screens render, with ${files.size} pictures`);
} finally { rmSync(dir,{ recursive:true,force:true }); }
