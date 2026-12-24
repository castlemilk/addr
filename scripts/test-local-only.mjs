// Property reads only open on the computer that runs addr, and a public launch stops when the flood study is there.
// Every file and figure here is invented.
import assert from "node:assert/strict";
import { mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,symlinkSync,writeFileSync } from "node:fs";
import http from "node:http";
import { networkInterfaces,tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { build } from "esbuild";

const load=async file=>{
  const {outputFiles}=await build({entryPoints:[file],bundle:true,write:false,format:"esm",platform:"node",packages:"external"});
  return import("data:text/javascript,"+encodeURIComponent(outputFiles[0].text));
};
const {HERE,isHere}=await load("src/lib/local/here.ts");
const local={host:"localhost:3008"};
for (const address of ["127.0.0.1","127.0.1.1","::1","::ffff:127.0.0.1"]) assert(isHere(address,local),address);
for (const address of ["192.168.1.4","::ffff:192.168.1.4","10.0.0.2","fe80::1","2001:db8::1","127.0.0.1.example","",undefined]) assert(!isHere(address,local),String(address));
for (const host of ["127.0.0.1:3008","[::1]:3008","localhost","addr.localhost:80"]) assert(isHere("127.0.0.1",{host}),host);
for (const host of ["addr.example","192.168.1.4:3008","localhost.example","0.0.0.0:3008",undefined]) assert(!isHere("127.0.0.1",{host}),String(host));
// A tunnel or proxy on this computer passes on someone else's request.
for (const extra of [{"x-forwarded-for":"192.0.2.7"},{"x-forwarded-for":"127.0.0.1, 192.0.2.7"},{"x-forwarded-for":""},{forwarded:"for=192.0.2.7"},{"x-real-ip":"192.0.2.7"},{"cf-connecting-ip":"192.0.2.7"}])
  assert(!isHere("127.0.0.1",{...local,...extra}),JSON.stringify(extra));
assert(isHere("127.0.0.1",{...local,"x-forwarded-for":"127.0.0.1"}));

// Over a real connection: the mark comes from the connection, so nobody can bring their own.
(await load("src/lib/local/watch.ts")).watch();
const server=http.createServer((request,response)=>response.end(request.headers[HERE] ?? "no"));
await new Promise(done=>server.listen(0,"0.0.0.0",done));
const {port}=server.address();
const ask=(hostname,headers={})=>new Promise((done,fail)=>http.get({hostname,port,headers,agent:false},r=>{let text="";r.on("data",d=>{text+=d;}).on("end",()=>done(text));}).on("error",fail));
assert.equal(await ask("127.0.0.1"),"1");
assert.equal(await ask("127.0.0.1",{host:"addr.example",[HERE]:"1"}),"no");
const outside=Object.values(networkInterfaces()).flat().find(i=>!i.internal && i.family==="IPv4")?.address;
if (outside) assert.equal(await ask(outside,{host:"localhost",[HERE]:"1","x-forwarded-for":"127.0.0.1"}),"no","A forged request from another address");
server.close();

// Where the website sends each property read. The first rule that fits wins, as in Next.
const {default:config}=await load("next.config.ts");
const rules=await config.rewrites();
const send=(target,here)=>rules.find(({source,has})=>(!has || here) &&
  new RegExp("^"+source.replaceAll(".","\\.").replace("/:path*","(?:/.*)?").replace(/:\w+\((.+?)\)/,"$1").replace(/:\w+/,"[^/]+")+"$","i").test(target))?.destination;
for (const rule of rules) if (rule.has) assert.deepEqual(rule.has,[{type:"header",key:HERE,value:"1"}]);
const catalog=JSON.parse(readFileSync("src/gen/property/v1/catalog.json","utf8"));
const elsewhere=[];
for (const {path:route,procedure} of catalog.operations) for (const target of [route.replace("{sal}","21755"),procedure,route.replace("{sal}","21755").toUpperCase()]) {
  assert.match(send(target,true),/^http:\/\/127\.0\.0\.1:/,target+" opens here");
  if (send(target,false)!=="/api/local-only") elsewhere.push(target);
}
// None of these reads the site index (src/lib/explorer/evidence.ts).
assert.deepEqual([...new Set(elsewhere.map(t=>t.toLowerCase()))].sort(),["/api/v1/compare/suburbs","/api/v1/search","/api/v1/suburbs",
  "/api/v1/suburbs/21755","/api/v1/suburbs/21755/boundary","/api/v1/suburbs/21755/properties"]);
for (const target of ["/api/v1/suburbs/..%2fsites","/api/v1/suburbs/21755/..%2f..%2fsites","/api/v1/suburbs/sites","/api/v1","/api/v1/"])
  assert.equal(send(target,false),"/api/local-only",target);

// No page or route reads the study or the utility records itself, which would go round the rules above.
const walk=at=>readdirSync(at,{withFileTypes:true}).flatMap(e=>e.isDirectory() ? walk(path.join(at,e.name)) : path.join(at,e.name));
const {metafile}=await build({entryPoints:walk("src/app").filter(f=>/\/(?:page|route)\.tsx?$/.test(f)),bundle:true,write:false,metafile:true,outdir:"/unused",
  platform:"node",format:"esm",jsx:"automatic",packages:"external",loader:{".css":"empty",".module.css":"empty"}});
for (const {entryPoint,inputs} of Object.values(metafile.outputs))
  for (const file of Object.keys(inputs)) assert(!/^src\/lib\/(?:sites\/read|design\/(?:utilities|water))\.ts$/.test(file),entryPoint+" reads "+file);
assert.match(readFileSync("src/app/explore/study/route.ts","utf8"),/ADDR_EXPLORER_STUDY !== "1" \|\| request\.headers\.get\(HERE\) !== "1"/);

// The launch check.
const {launchProblems}=await load("src/lib/public/launch.ts");
const folder=mkdtempSync(path.join(tmpdir(),"addr-launch-"));
const make=(name,study,table="metadata")=>{
  const file=path.join(folder,name);
  mkdirSync(path.dirname(file),{recursive:true});
  const db=new DatabaseSync(file);
  db.exec("CREATE TABLE "+table+"(key TEXT,value TEXT)");
  db.prepare("INSERT INTO "+table+" VALUES('release',?)").run(JSON.stringify({version:"v",study}));
  db.close();
  return file;
};
const found=async (env={})=>(await launchProblems([folder],env)).join("\n");
const remove=name=>rmSync(path.join(folder,name),{recursive:true});
try {
  make("suburbs/releases/a.sqlite","",'manifest');make("register/analysis.sqlite","");
  writeFileSync(path.join(folder,"suburbs/current.json"),"{}");
  assert.equal(await found(),"","The files the site needs are fine");
  assert.deepEqual(await launchProblems([path.join(folder,"missing")],{}),[]);
  for (const name of ["ADDR_LOCAL_FLOOD_STUDY","ADDR_LOCAL_UTILITIES","ADDR_EXPLORER_STUDY"]) assert.match(await found({[name]:"1"}),new RegExp(name));
  make("deep/er/renamed.bin","digest");
  assert.match(await found(),/renamed\.bin is a database built with the flood study/);
  remove("deep");
  make("property-register/analysis-local.sqlite","");
  assert.match(await found(),/analysis-local\.sqlite is the site index/);
  remove("property-register");
  mkdirSync(path.join(folder,"study"));
  for (const name of ["ids.json","attrs.json","extents.geojson"]) writeFileSync(path.join(folder,"study",name),"{}");
  assert.equal((await launchProblems([folder],{})).length,3,"A copy of the study in any version");
  remove("study");
  const other=mkdtempSync(path.join(tmpdir(),"addr-launch-"));
  try {
    writeFileSync(path.join(other,"analysis-local.sqlite-wal"),"");
    symlinkSync(other,path.join(folder,"link"));
    assert.match(await found(),/analysis-local\.sqlite-wal/,"A link is followed");
  } finally { rmSync(other,{recursive:true}); }
  rmSync(path.join(folder,"link"));
  writeFileSync(path.join(folder,"broken.db"),"SQLite format 3\0 and nothing more");
  assert.match(await found(),/can’t be read/,"A database that can’t be opened stops a launch");
} finally { rmSync(folder,{recursive:true,force:true}); }

// Both lists of the study's files are the same.
const pins=text=>[...text.matchAll(/"([0-9a-f]{64})"/g)].map(m=>m[1]);
assert.deepEqual(pins(readFileSync("src/lib/public/launch.ts","utf8")),pins(readFileSync("scripts/ml/flood_study.py","utf8").split("PINS = {")[1].split("}")[0]));
assert.match(readFileSync("src/lib/public/start.ts","utf8"),/process\.exit\(1\)/);
// If the start-up hook goes missing, as it does from Next's own standalone folder, the site opens nothing.
const guard=/process\.env\.ADDR_PUBLIC_READY/;
assert.match(readFileSync("src/lib/public/start.ts","utf8"),guard);
const proxy=readFileSync("src/proxy.public.ts","utf8");
assert.match(proxy,guard);assert(proxy.search(guard)<proxy.indexOf("isPublic(request"));
assert.match(readFileSync("scripts/public/package.mjs","utf8"),/instrumentation\.js\.nft\.json/);
console.log("PASS local only: property reads stay on this computer, and the flood study stops a launch");
