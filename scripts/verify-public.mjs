// Starts the built public site on an invented release and asks it for everything in the repo over HTTP. No browser.
//   task public:build && node scripts/verify-public.mjs [dist/public/<name>]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync,mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { createRequire } from "node:module";
import { networkInterfaces,tmpdir } from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { build } from "esbuild";
import { news,places,release,secrets } from "./public-fixture.mjs";

// A package runs by itself, from its own folder, as it will on the server.
const packed=path.resolve(process.argv[2] ?? "dist/public/latest"),built=path.join(packed,".next-public");
for (const file of [".next-public/BUILD_ID","bin/geoserver","bin/property-evidence.cjs"]) assert(existsSync(path.join(packed,file)),"Build "+file+" first");
const folder=mkdtempSync(path.join(tmpdir(),"addr-public-")),children=[];
const free=()=>new Promise(done=>{const s=createServer().listen(0,"127.0.0.1",()=>{const {port}=s.address();s.close(()=>done(port));});});
const run=(command,args,env)=>{
  const child=spawn(command,args,{cwd:packed,env:{PATH:process.env.PATH,HOME:process.env.HOME,NEXT_TELEMETRY_DISABLED:"1",ADDR_PUBLIC:"1",ADDR_SUBURBS_DIR:path.join(folder,"suburbs"),
    ADDR_UPDATES_DIR:path.join(folder,"updates"),ADDR_COMMUNITY_DIR:path.join(folder,"community"),...env},stdio:["ignore","pipe","pipe"]});
  child.text="";
  for (const pipe of [child.stdout,child.stderr]) pipe.on("data",data=>{child.text+=data;});
  children.push(child);
  return child;
};
const walk=at=>readdirSync(at,{withFileTypes:true}).flatMap(e=>e.isDirectory() ? walk(path.join(at,e.name)) : path.join(at,e.name));

try {
  release(path.join(folder,"full"));
  const {outputFiles}=await build({stdin:{resolveDir:process.cwd(),loader:"ts",contents:`
    export { publish } from "./scripts/public/release";
    export { batch } from "./scripts/updates/normalize";
    export { store,previous,writer } from "./scripts/updates/storage";
    export { resolveTarget } from "./src/lib/updates/scope";`},bundle:true,write:false,format:"cjs",platform:"node",packages:"external"});
  const loaded={exports:{}};
  new Function("module","exports","require",outputFiles[0].text)(loaded,loaded.exports,createRequire(path.resolve("package.json")));
  await loaded.exports.publish(path.join(folder,"full"),path.join(folder,"suburbs"));
  Object.assign(process.env,{ADDR_PUBLIC:"1",ADDR_SUBURBS_DIR:path.join(folder,"suburbs"),ADDR_UPDATES_DIR:path.join(folder,"updates")});
  news(loaded.exports);
  // The build fixes the service's port, so the check has to use the same one.
  const manifest=readFileSync(path.join(built,"routes-manifest.json"),"utf8");
  const web=await free(),service=/http:\/\/127\.0\.0\.1:(\d+)\/api\/v1\/suburbs"/.exec(manifest)[1];
  const site="http://localhost:"+web;
  // A preview, because this computer may hold the study. It listens to everyone and answers only this computer.
  const preview={ADDR_PUBLIC_PREVIEW:"1"};
  run("./bin/geoserver",["-port",service],preview);
  const start=(host,port,env)=>run(process.execPath,["server.js"],{HOSTNAME:host,PORT:String(port),...env});
  const next=start("0.0.0.0",web,preview);
  for (let i=0;;i++) {
    if (await fetch(site+"/api/v1/suburbs?q=fixture").then(r=>r.ok,()=>false)) break;
    if (i>80 || next.exitCode!=null) throw Error("The public site didn’t start\n"+children.map(c=>c.text).join("\n"));
    await delay(250);
  }
  const ask=(url,init)=>fetch(url.startsWith("http") ? url : site+url,{redirect:"manual",...init});
  const html={headers:{accept:"text/html"}};
  const vale="/suburbs/vic/"+places[0].slug;

  // Everything a visitor should get.
  const pages=["/","/suburbs","/suburbs?state=VIC",vale,"/suburbs/act/"+places[2].slug,"/news","/news?place=29991","/brief?place=29991","/brief/weekly","/privacy","/terms","/credits"];
  const reads=["/api/v1/suburbs?q=fixture&limit=5","/api/v1/suburbs/29991","/api/v1/suburbs/80991","/api/v1/suburbs/29991/boundary","/api/v1/compare/suburbs?codes=29991,29992",
    "/api/brief?place=29991","/api/brief?place=29991&view=week","/api/updates?place=29991","/health"];
  const {version}=(await (await ask(reads[0])).json()).release;
  reads.push(...["part=VIC","part=ACT","context=29991","measure=population","measure=price&q=fixture"].map(q=>"/api/suburbs/map?version="+version+"&"+q));
  const seen=new Map();
  for (const url of [...pages,...reads,"/icon.svg","/favicon.ico","/addr/spots/bench.webp"]) {
    let r=await ask(url,pages.includes(url) ? html : undefined);
    if (r.status===307) r=await ask(new URL(r.headers.get("location"),site).href,html);
    assert.equal(r.status,200,url+" "+r.status);
    assert(!r.headers.has("set-cookie"),url+" sets a cookie");
    if (!/image/.test(r.headers.get("content-type"))) seen.set(url,await r.text());
  }
  assert(seen.get(vale).includes(places[0].name));
  assert(seen.get("/").includes("Fixture notice for the state") && seen.get("/api/updates?place=29991").includes("Fixture works in the suburb"));

  // Everything else in the repo, by every method that could change something.
  const catalog=JSON.parse(readFileSync("src/gen/property/v1/catalog.json","utf8"));
  const open=/^\/(?:$|suburbs$|suburbs\/\[state\](?:\/\[slug\])?$|news$|privacy$|terms$|credits$|brief(?:\/weekly)?$|api\/(?:brief|updates|suburbs\/map)$)/;
  const routes=[...new Set(walk("src/app").filter(f=>/\/(?:page|route)\.tsx?$/.test(f)).map(f=>"/"+path.relative("src/app",path.dirname(f))))];
  const held=[...routes.filter(r=>!open.test(r)).map(r=>r.replace("[state]","vic").replace("[slug]",places[0].slug).replaceAll(/\[\w+\]/g,"example")),
    ...catalog.operations.filter(o=>!["suburbs","suburbProfile","suburbBoundary","compareSuburbs"].includes(o.operationId))
      .map(o=>o.path.replace("{sal}","29991").replace("{key}","00000000-0000-4000-8000-000000000001").replace("{layer}","roofs")),
    ...catalog.operations.map(o=>o.procedure),
    ...walk("public").map(f=>"/"+path.relative("public",f)).filter(f=>!/^\/addr\/(?:spots|community\/(?:landscapes|neighbourhood))/.test(f)),
    "/api/suburbs/map?version="+version+"&sal=29991","/api/suburbs/map?version="+version+"&sal=29991&outlines=144,-38,146,-37",
    "/_next/image?w=640&q=75&url=%2Faddr%2Faerial.webp","/_next/image?w=640&q=75&url=%2Fapi%2Fscenes%2Fimage%3Fid%3D1","/tiles/1/1/1.pbf","/healthz","/%61pi/ingest"];
  // The browser code has no property, working tool or real home in it either.
  for (const file of walk(path.join(built,"static"))) if (/\.(?:js|css)$/.test(file)) {
    const code=readFileSync(file,"utf8");
    for (const word of ["Cambridge Road","/api/community","/api/homes","/api/explore","/api/v1/properties","/api/scenes","arcgisonline","mt1.google"]) assert(!code.includes(word),file+" holds "+word);
  }
  let refused=0;
  const queue=held.flatMap(url=>["GET","POST"].map(method=>[url,method])).concat([...open.source ? pages.concat(reads) : []].map(url=>[url,"POST"]));
  await Promise.all(Array.from({length:8},async ()=>{
    for (let job;(job=queue.pop());) {
      const [url,method]=job;
      const r=await ask(url,{method,headers:{accept:"text/html","next-action":"0".repeat(40)},...(method==="POST" && {body:"{}"})});
      assert.equal(r.status,404,method+" "+url+" answered "+r.status);
      refused++;
    }
  }));

  // The missing page is addr's own, and a missing suburb is still a 404.
  const missing=await ask("/reports",html);
  assert.equal(missing.status,404);
  assert((await missing.text()).includes("Nothing at this address"));
  assert.equal((await ask("/suburbs/vic/nowhere",html)).status,404);
  // The full release these came from holds each of these. None may show.
  for (const [url,text] of seen) for (const [name,secret] of Object.entries(secrets)) assert(!text.toLowerCase().includes(String(secret).toLowerCase()),url+" shows "+name);
  for (const measure of ["flood","planning","properties"]) assert.equal((await ask("/api/suburbs/map?version="+version+"&measure="+measure)).status,400,measure);
  assert(!existsSync(path.join(folder,"community")),"The site made a community database");
  {
    // The server's own checks, against this running copy.
    const health=run(process.execPath,["bin/health.cjs",site],{});
    assert.equal(await new Promise(done=>health.on("exit",done)),0,health.text);
    const backup=run(process.execPath,["bin/backup.cjs",path.join(folder,"backups")],{});
    assert.equal(await new Promise(done=>backup.on("exit",done)),0,backup.text);
    assert.equal(readdirSync(path.join(folder,"backups")).length,1);
  }
  const outside=Object.values(networkInterfaces()).flat().find(i=>!i.internal && i.family==="IPv4")?.address;
  if (outside) assert.equal((await fetch("http://"+outside+":"+web+"/suburbs",{headers:{"x-forwarded-for":"127.0.0.1","x-addr-here":"1"}})).status,403,"The preview answered another address");

  // A trial starts with the owner's words still missing, and asks search engines to stay away.
  const port=await free(),trial=start("localhost",port,{ADDR_PUBLIC_TRIAL:"1"});
  let tried;
  for (let i=0;i<80 && !tried?.ok && trial.exitCode==null;i++) {
    await delay(250);
    tried=await fetch("http://localhost:"+port+"/health").catch(()=>undefined);
  }
  assert(tried?.ok,"The trial didn’t start\n"+trial.text);
  assert.equal(tried.headers.get("x-robots-tag"),"noindex");
  assert.equal((await fetch("http://localhost:"+port+"/")).headers.get("x-robots-tag"),"noindex");
  assert.equal((await fetch("http://localhost:"+port+"/reports")).status,404);
  assert.equal((await ask("/")).headers.get("x-robots-tag"),null);
  trial.kill();

  // Without the preview setting, an invented copy of the flood study stops the launch.
  mkdirSync(path.join(folder,"updates"),{recursive:true});
  writeFileSync(path.join(folder,"updates","analysis-local.sqlite"),"");
  const stopped=start("localhost",await free(),{});
  assert.equal(await new Promise((done,fail)=>{stopped.on("exit",done);delay(20_000,undefined,{ref:false}).then(()=>fail(Error("The site started beside the study")));}),1,stopped.text);
  assert.match(stopped.text,/didn’t start[^]*analysis-local\.sqlite/);
  // The words only the owner can add. Once they are in owner.ts, this stops asking.
  const said=readFileSync("src/lib/public/owner.ts","utf8").split("owner:Owner=")[1].split("};")[0];
  if (said.includes(":\"\"")) assert.match(stopped.text,/pages still need /);
  // A trial forgives those words and not the study.
  const beside=start("localhost",await free(),{ADDR_PUBLIC_TRIAL:"1"});
  assert.equal(await new Promise((done,fail)=>{beside.on("exit",done);delay(20_000,undefined,{ref:false}).then(()=>fail(Error("The trial started beside the study")));}),1,beside.text);
  assert.match(beside.text,/didn’t start[^]*analysis-local\.sqlite/);
  console.log("PASS public site: "+seen.size+" pages and reads answered, "+refused+" requests refused.");
} finally {
  for (const child of children) child.kill();
  rmSync(folder,{recursive:true,force:true});
}
