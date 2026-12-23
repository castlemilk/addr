// The planning map beside a private water study. Every shape and figure here is invented, and round on purpose.
import assert from "node:assert/strict";
import { readdirSync,readFileSync,statSync } from "node:fs";
import path from "node:path";
import { build } from "esbuild";
import { page } from "./render-page.mjs";

const {outputFiles}=await build({entryPoints:["src/lib/sites/flood.ts"],bundle:true,write:false,format:"esm",platform:"node",packages:"external"});
const {mapSays,onThisComputer,split}=await import("data:text/javascript,"+encodeURIComponent(outputFiles[0].text));

const site={planningM2:100,studyM2:200,planningBuildingM2:0,studyBuildingM2:null};
assert.match(mapSays(site,"planning"),/misses the mapped building/);
assert.match(mapSays(site,"study"),/isn’t known/,"an unknown building is never a miss");
assert.match(mapSays({...site,studyBuildingM2:5},"study"),/reaches the mapped building/);
assert.match(mapSays({planningM2:0},"planning"),/isn’t proof it can’t flood/);
assert.match(mapSays({planningM2:null},"planning"),/no reading/);
const totals={sites:100,compared:100,planningChecked:100,planningHits:30,studyHits:20,both:10};
assert.deepEqual(split(totals,true).map(r=>r[1]),[20,10,10,60]);
assert.equal(split(totals,true).reduce((n,r)=>n+r[1],0),totals.sites,"every block is counted once");
assert.deepEqual(split(totals,false),[["On the planning map",30],["Not on it",70]],"no word of a study where none is installed");
assert.deepEqual(split({...totals,compared:90,planningChecked:95},true).map(r=>r[0]),["On the planning map","Not on it","No reading","On the study"],"blocks missing one map are never called clear of both");
for (const host of ["localhost","127.0.0.1","127.0.1.1","[::1]","addr.localhost"]) assert(onThisComputer(host),host);
for (const host of ["addr.example","192.168.1.4","10.0.0.2","localhost.example","127.0.0.1.example","0.0.0.0",""]) assert(!onThisComputer(host),host);

const ring=(a,b)=>({type:"Polygon",coordinates:[[[145,-37],[145+a,-37],[145+a,-37+b],[145,-37+b],[145,-37]]]});
const id="00000000-0000-4000-8000-000000000001";
const block={...site,studyM2:222,commonM2:77,lotM2:1000,addresses:[{lon:145,lat:-37}],lot:ring(.0003,.0003),layers:[{kind:"planning",geometry:ring(.0001,.0001)},{kind:"study",geometry:ring(.0002,.0002)},{kind:"footprint",geometry:ring(.00005,.00005)}]};
const asked=[];
const read=study=>url=>{
  asked.push(url);
  return url.includes("assessment") ? {site:block,release:{version:"v",study}} : {totals};
};
const view=await page("src/components/sites/FloodMaps.tsx");
const show=(study,here)=>{ globalThis.pageHere=here;return view({uuid:id,street:"EXAMPLE STREET"},read(study)); };
const private_=["222","77 m²","side by side","data-side=\"study\"","On both maps","Melbourne Water"];

const both=show("digest",true);
for (const part of private_) assert(both.includes(part),part);
assert(both.includes("Don’t share this page"));
assert.equal([...both.matchAll(/<svg viewBox="([^"]+)"/g)].map(m=>m[1]).filter((v,i,all)=>v.includes(".") && all.indexOf(v)===i).length,1,"both plans share one frame");
for (const [name,html] of [["no study",show("",true)],["another computer",show("digest",false)],["neither",show("",false)]]) {
  for (const part of private_) assert(!html.includes(part),name+" shows "+part);
  assert(html.includes("A flood overlay, and what it doesn’t say") && html.includes("The second map"),name);
}
assert(show("",true).includes("No study is installed here"));
assert(show("digest",false).includes("only shows on the computer that holds it"));
assert.equal(view({uuid:id},()=>undefined),"","nothing where the district isn’t installed");
assert(asked.some(url=>url.includes("streetName=EXAMPLE+STREET")) && asked.every(url=>url.startsWith("/api/v1/")),"it only asks the property service, which holds the study back");

// The study needs a switch that no hosted copy sets, and the service refuses it off this computer.
function* files(at) { for (const name of readdirSync(at)) { const file=path.join(at,name);if (name==="node_modules" || name===".wrangler") continue;if (statSync(file).isDirectory()) yield* files(file);else yield file; } }
for (const file of ["Dockerfile",...files("k8s"),...files("deploy")]) if (/\.(?:ya?ml|json|mjs|ts|toml|md|sh)$|Dockerfile$/.test(file))
  assert(!readFileSync(file,"utf8").includes("ADDR_LOCAL_FLOOD_STUDY"),file+" turns on the private study");
assert.match(readFileSync("cmd/server/main.go","utf8"),/ADDR_LOCAL_FLOOD_STUDY"\) == "1" && !net\.ParseIP\(\*bindHost\)\.IsLoopback\(\)/);
console.log("PASS two flood maps: the split, the words, and nothing private without the study or away from its computer");
