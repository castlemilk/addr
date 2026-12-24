// Fieldwork at night: every rule that sets both a background and its text stays readable, no page surface is
// left at its day white, and photographs, maps and measured plans keep their day colours.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { load } from "./property-layer-fixtures.mjs";

const root="src/components/annotations/";
const files=readdirSync(root,{recursive:true}).filter(file=>file.endsWith(".css"));
const sheets=files.map(file=>[file,readFileSync(root+file,"utf8").replace(/\/\*[\s\S]*?\*\//g,"")]);
const night=value=>value.replace(/light-dark\([^(),]+,([^()]+)\)/g,"$1");
const names={};
for (const [,css] of sheets) for (const [,name,value] of css.matchAll(/(--[\w-]+):\s*(light-dark\([^)]*\)|#[\da-f]+)/gi)) names[name]??=night(value);
const colour=value=>night(value ?? "").replace(/var\((--[\w-]+)\)/g,(all,name)=>names[name] ?? all).match(/#[\da-f]{3,8}\b|\bwhite\b/i)?.[0];
function light(value) {
  let hex=value.toLowerCase()==="white" ? "ffffff" : value.slice(1);
  if (hex.length<5) hex=[...hex].map(c=>c+c).join("");
  const [r,g,b]=[0,2,4].map(i=>parseInt(hex.slice(i,i+2),16)/255).map(v=>v<=.04045 ? v/12.92 : ((v+.055)/1.055)**2.4);
  return .2126*r+.7152*g+.0722*b;
}
const contrast=(a,b)=>{const [x,y]=[light(a),light(b)].sort((p,q)=>q-p);return (x+.05)/(y+.05);};
assert.equal(Math.round(contrast("#000","white")),21);

// These stay in day, or are dark in both.
const kept=/\.fw-login|\.fw-google|\.fw-(image-canvas|map|canvas|drawing-surface|vertex|edge-|report-map)(?![\w])|\.pr-map|\.ex-(area-)?map|\.sq-map|\.ps-(?!launch)|\.leaflet|\.pr-aerial/;
let pairs=0;
for (const [file,css] of sheets) for (const [,selector,body] of css.matchAll(/([^{};]*)\{([^{}]*)\}/g)) {
  const rule=selector.trim(),set=Object.fromEntries([...body.matchAll(/(?:^|;)\s*([\w-]+)\s*:\s*([^;]*)/g)].map(m=>[m[1],m[2]]));
  if (kept.test(rule)) continue;
  const back=colour(set.background ?? set["background-color"]),text=colour(set.color);
  if (back && text) { pairs++; assert(contrast(back,text)>=4.5,`${file}: ${rule} is ${contrast(back,text).toFixed(1)} to 1 at night`); }
  else if (back && back.length!==9) assert(light(back)<.85,`${file}: ${rule} is still ${back} at night`);
}
assert(pairs>60,"the rules were read");

const base=sheets.find(([file])=>file==="annotations.css")[1];
const day=base.match(/:root\[data-fieldwork="night"\] :is\(([^)]*)\) \{ color-scheme:light/)[1];
for (const part of [".fw-canvas",".fw-report-map",".pr-map",".ex-area-map",".sq-map"]) assert(day.includes(part),part+" keeps its day colours");
assert.match(base,/:root\[data-fieldwork="night"\] :is\(\.fa, \.fw-app, \.fw-dialog\) \{ color-scheme:dark/);
assert.match(base,/\.fa, \.fw-app, \.fw-dialog \{ color-scheme:light/,"day is the default, whatever the computer prefers");

// The reader's choice, not the computer's.
const source=readFileSync("src/lib/annotations/night.ts","utf8");
assert.doesNotMatch(source,/prefers-color-scheme/);
assert(typeof load("src/lib/annotations/night.ts").useNight==="function");
console.log(`Fieldwork at night passed. ${pairs} pairs readable, no page left in day white, and photos and maps unchanged.`);
