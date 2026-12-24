// Checks the public site's list against everything in the repo: each page, route, file and property read is either
// named in src/lib/public/routes.ts or refused. A new page that nobody listed fails here if it would open.
import assert from "node:assert/strict";
import { existsSync,readdirSync,readFileSync } from "node:fs";
import path from "node:path";
import { build } from "esbuild";

const load=async (file,env={})=>{
  const {outputFiles}=await build({entryPoints:[file],bundle:true,write:false,format:"esm",platform:"node",packages:"external",
    define:Object.fromEntries(Object.entries(env).map(([k,v])=>["process.env."+k,JSON.stringify(v)]))});
  return import("data:text/javascript,"+encodeURIComponent(outputFiles[0].text));
};
const {isPublic,publicPages,publicData,publicProperty,publicFiles}=await load("src/lib/public/routes.ts");
const open=(target,method="GET")=>{const url=new URL(target,"http://addr.example");return isPublic(method,url.pathname,url.searchParams);};
const walk=at=>readdirSync(at,{withFileTypes:true}).flatMap(entry=>entry.isDirectory() ? walk(path.join(at,entry.name)) : path.join(at,entry.name));

const app=walk("src/app");
const address=file=>"/"+path.relative("src/app",path.dirname(file)).split(path.sep).filter(Boolean).join("/");
const listed=[...Object.keys(publicPages),...Object.keys(publicData)].sort();

// A public build compiles these files and no others.
const compiled=app.filter(file=>/(?:^|\/)(?:page|route)\.public\.tsx?$/.test(file)).map(address).sort();
assert.deepEqual(compiled,listed,"The list and the .public files name the same routes");
for (const file of app.filter(file=>/\.public\.tsx?$/.test(file))) {
  assert(/^(?:page|route|layout|not-found|error)\.public\.tsx?$/.test(path.basename(file)),"Unexpected public file "+file);
}

const sample=route=>route.replace("[state]","vic").replace("[slug]","mooroolbark").replaceAll(/\[(?:uuid|id|slug|file)\]/g,"example");
const every=[...new Set(app.filter(file=>/(?:^|\/)(?:page|route)\.tsx?$/.test(file)).map(address))];
assert(every.length>90,"Every page and route is checked");
let held=0;
for (const route of every) {
  const target=sample(route);
  if (listed.includes(route)) assert(open(target),"Open: "+target);
  else {assert(!open(target),"Held: "+target);held++;}
  for (const method of ["POST","PUT","PATCH","DELETE","OPTIONS","TRACE"]) assert(!open(target,method),method+" "+target);
}
// The routes that change something or start work, by name, so a slip in the walk above can't hide them.
for (const target of ["/api/ingest","/api/community","/api/scenes","/api/scenes/extract","/api/scenes/training","/api/reviews","/api/scenes/roof",
  "/api/depth","/api/scenes/self-review","/annotations","/map","/explore","/explore/study","/reports","/reports/example/street","/community",
  "/mooroolbark","/suburbs/vic/mooroolbark/above","/suburbs/vic/mooroolbark/scan","/homes","/measured","/everything","/queues","/scenes","/mcp","/healthz"]) {
  assert(!open(target),"Held: "+target);
}

// The property service: REST, and the RPC paths its MCP and SDK clients use.
const catalog=JSON.parse(readFileSync("src/gen/property/v1/catalog.json","utf8"));
const reads=[];
for (const {path:route,procedure} of catalog.operations) {
  const target=route.replace("{sal}","21755").replace("{key}","29790").replace("{layer}","roofs");
  if (open(target)) reads.push(route);
  assert(!open(procedure) && !open(procedure,"POST"),"Held: "+procedure);
}
assert.deepEqual(reads.map(r=>r.replace("{sal}",":sal")),Object.keys(publicProperty));

// Files in public/. Each is on the list or refused, directly and through the image resizer.
const files=walk("public").map(file=>"/"+path.relative("public",file).split(path.sep).join("/"));
const shown=file=>/^\/addr\/(?:spots|community\/landscapes)\/|^\/addr\/community\/neighbourhood\.webp$/.test(file);
for (const file of files) {
  assert.equal(open(file),shown(file),file);
  assert.equal(open("/_next/image?w=640&q=75&url="+encodeURIComponent(file)),shown(file),"Resized "+file);
}
for (const file of publicFiles.filter(file=>file.startsWith("/addr") && !file.includes("*"))) assert(existsSync("public"+file),file);

// Other ways to spell a held address, and other things to ask the image resizer for.
const {origin}=JSON.parse(readFileSync("src/lib/community/artwork.json","utf8"));
for (const target of ["/%61pi/ingest","/api/ingest/","/API/ingest","//api/ingest","/suburbs/..%2fapi%2fingest","/suburbs/vic/..%5capi","/suburbs/vic/a/../../../api/ingest",
  "/api/v1","/api/v1/","/api/v1/openapi.json","/api/v1/suburbs/21755/properties","/api/v1/suburbs/99999999","/api/v1/suburbs/21755/boundary/x",
  "/_next/data/x/reports.json","/_next/static/..%2f..%2fserver/app.js","/_next/static/%2e%2e/x","/_next/mcp","/__nextjs_original-stack-frame",
  "/_next/image","/_next/image?url=/api/scenes/image?id=1","/_next/image?url=/addr/spots/bench.webp&url=/addr/aerial.webp",
  "/_next/image?url=http://127.0.0.1:8085/api/v1","/_next/image?url="+origin+"/other.webp","/_next/image?url="+origin+".example/addr/community/landscapes/21755.webp",
  "/.env","/data/updates/updates.sqlite"]) assert(!open(target),target);
for (const target of ["/","/suburbs/VIC","/news?place=21755","/suburbs/vic/st-kilda?from=q%3Dst&compare=21755,21354","/brief?place=21755","/api/v1/suburbs?q=perth",
  "/_next/static/chunks/0-a_b~c.js","/_next/image?url="+origin+"/addr/community/landscapes/21755.webp&w=640&q=75","/favicon.ico","/icon.svg"]) assert(open(target),target);
assert(open("/","HEAD"));

// The build setting is written into the code, so a public build can't be started as a local one.
const config=readFileSync("next.config.ts","utf8");
assert.match(config,/pageExtensions: \["public\.tsx", "public\.ts"\]/);
assert(!/matcher/.test(readFileSync("src/proxy.public.ts","utf8").replaceAll(/\/\/.*/g,"")),"The check covers every request");
const mode=await load("src/lib/public/mode.ts",{NEXT_PUBLIC_ADDR_PUBLIC:"1"});
delete process.env.ADDR_PUBLIC;
assert(mode.publicMode() && mode.publicSite);
const local=await load("src/lib/public/mode.ts",{NEXT_PUBLIC_ADDR_PUBLIC:""});
assert(!local.publicMode() && !local.publicSite);
process.env.ADDR_PUBLIC="1";
assert(local.publicMode(),"A worker or command outside the build follows the setting");
delete process.env.ADDR_PUBLIC;

console.log("PASS public mode: "+listed.length+" routes and "+reads.length+" reads open, "+held+" routes and "+(catalog.operations.length-reads.length)+" reads refused.");
