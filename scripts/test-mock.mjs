// The mock environment keeps apart from real data, live services and anything that ships (docs/local-mock.md).
import assert from "node:assert/strict";
import { execFileSync,spawnSync } from "node:child_process";
import { cpSync,existsSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,symlinkSync,writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const work=mkdtempSync(path.join(tmpdir(),"addr-mock-test-")),repo=path.join(work,"repo");
const put=(file,text)=>{const at=path.join(repo,file);mkdirSync(path.dirname(at),{recursive:true});writeFileSync(at,text);};
const copyCode=path.join(repo,"scripts/mock/copy.mjs");
/** Runs a few lines against the copy code of the small repo made here. */
const inside=(code,extra={})=>spawnSync(process.execPath,["--input-type=module","-e",`import * as m from ${JSON.stringify(pathToFileURL(copyCode).href)};${code}`],{encoding:"utf8",env:{PATH:process.env.PATH,HOME:process.env.HOME,...extra}});
try {
  // A repo with real data, keys and a link out of it, as on addr's own computer.
  cpSync("scripts/mock",path.join(repo,"scripts/mock"),{recursive:true});
  for (const [file,text] of Object.entries({".gitignore":"/data/*\n!/data/imagery/\n.env*\n/.mock/\n","src/page.ts":"one","data/homes.sqlite":"REAL","data/imagery/a/provenance.json":"{}",".env.local":"KEY=real",".env":"KEY=real","pnpm-lock.yaml":"x"})) put(file,text);
  writeFileSync(path.join(work,"outside.txt"),"REAL");symlinkSync(path.join(work,"outside.txt"),path.join(repo,"linked.txt"));
  execFileSync("git",["init","-q"],{cwd:repo});
  // Even a key or a data file that someone added to git stays behind.
  execFileSync("git",["add","-f",".env","data/homes.sqlite","src/page.ts"],{cwd:repo});
  let ran=inside("m.claim();m.sync();");
  assert.equal(ran.status,0,ran.stderr);
  const copy=path.join(repo,".mock/addr"),walk=at=>readdirSync(at,{withFileTypes:true}).flatMap(e=>e.isDirectory() ? walk(path.join(at,e.name)) : path.relative(copy,path.join(at,e.name)));
  const files=walk(copy);
  assert(files.includes("src/page.ts") && files.includes("data/imagery/a/provenance.json"));
  assert.deepEqual(files.filter(f=>/\.env|homes\.sqlite|linked|pnpm-lock/.test(f)),[],"No key, data, link or lock file is copied");

  // Edits and removals follow. Data made in the copy stays until a reset, and a reset never touches the real folder.
  put("src/page.ts","two, longer");put("src/new.ts","new");mkdirSync(path.join(copy,"data/suburbs"),{recursive:true});writeFileSync(path.join(copy,"data/suburbs/mock.sqlite"),"MOCK");
  inside("m.sync();");
  assert.equal(readFileSync(path.join(copy,"src/page.ts"),"utf8"),"two, longer");
  rmSync(path.join(repo,"src/new.ts"));inside("m.sync();");
  assert(!existsSync(path.join(copy,"src/new.ts")) && existsSync(path.join(copy,"data/suburbs/mock.sqlite")));
  inside("m.clear();");
  assert(!existsSync(path.join(copy,"data/suburbs")) && existsSync(path.join(copy,"src/page.ts")));
  inside("m.clear(true);");
  assert(!existsSync(path.join(repo,".mock")));
  assert.equal(readFileSync(path.join(repo,"data/homes.sqlite"),"utf8"),"REAL");

  // It refuses a folder that is, or could be, somebody's real one.
  for (const bad of ["data","data/mock",".","src",path.join(work,"link")]) {
    if (bad.endsWith("link")) {mkdirSync(path.join(work,"target"),{recursive:true});symlinkSync(path.join(work,"target"),bad);}
    ran=inside("m.claim();m.clear(true);",{ADDR_MOCK_HOME:bad});
    assert.notEqual(ran.status,0,bad+" is refused");
  }
  assert(existsSync(path.join(repo,"src/page.ts")) && existsSync(path.join(repo,"data/homes.sqlite")));

  // Nothing in this terminal reaches the programs it starts.
  const secrets={DATABASE_URL:"postgres://real",ANNOTATION_TOKEN:"real",CRM_TOKEN:"real",ADDR_SUBURBS_DIR:"/real",ADDR_COMMUNITY_DIR:"/real",ADDR_LISTINGS_FILE:"/real",ADDR_LOCAL_REGISTER_DIR:"/real",
    ADDR_LOCAL_FLOOD_STUDY:"1",ADDR_LOCAL_UTILITIES:"1",NEXT_PUBLIC_GEO_SERVICE_URL:"https://real.example",GOOGLE_MAPS_KEY:"real",DB_PATH:"/real",PORT:"1",ADDR_PUBLIC:"1"};
  Object.assign(process.env,secrets);
  const {env,webEnv}=await import("./mock/env.mjs");
  for (const made of [env(),webEnv()]) {
    assert.doesNotMatch(JSON.stringify(made),/real/i);
    for (const key of ["DATABASE_URL","ANNOTATION_TOKEN","ADDR_SUBURBS_DIR","ADDR_LOCAL_FLOOD_STUDY","ADDR_LOCAL_UTILITIES","ADDR_PUBLIC","DB_PATH","PORT"]) assert(!(key in made),key);
    assert.equal(made.ADDR_MOCK,"1");
  }
  for (const key of Object.keys(secrets)) delete process.env[key];

  // The fence: this computer answers, nothing else is asked, and a program Node starts gets no way out either.
  const server=createServer((_,response)=>response.end("here"));
  await new Promise(done=>server.listen(0,"127.0.0.1",done));
  const {spawn}=await import("node:child_process"),code=`
    const ask=url=>fetch(url).then(r=>r.text(),e=>e.cause?.code ?? e.code);
    console.log(await ask("http://127.0.0.1:${server.address().port}"),await ask("https://example.com"),await ask("http://93.184.215.14"));
    const {execFileSync}=await import("node:child_process");console.log(execFileSync("/usr/bin/env",{env:{HTTPS_PROXY:"http://real.example"}}).toString().includes("HTTPS_PROXY=http://127.0.0.1:9"));`;
  const child=spawn(process.execPath,["--input-type=module","-e",code],{env:webEnv()});
  let said="";child.stdout.on("data",d=>{said+=d;});child.stderr.on("data",d=>{said+=d;});
  await new Promise(done=>child.once("close",done));server.close();
  assert.equal(said.trim(),"here EMOCKFENCE EMOCKFENCE\ntrue");

  // The fence is around the servers. A page asks for its own map pictures, so each map has to say where from.
  for (const file of readdirSync("src",{recursive:true}).filter(f=>/\.tsx?$/.test(f)).map(f=>path.join("src",f))) for (const line of readFileSync(file,"utf8").split("\n"))
    if (/https:\/\/tile\.openstreetmap\.org/.test(line)) assert.match(line,/mapTiles\("https/,file+" asks the live map from the mock environment");

  // A long page's picture is joined from pieces, and one that starts over at the top is noticed.
  const {join}=await import("./mock/lib/pictures.mjs"),{default:sharp}=await import("sharp"),plain=(background,height)=>sharp({create:{width:60,height,channels:3,background}});
  const mark=await plain("#1c1a45",12).png().toBuffer(),top=await plain("#fff",500).composite([{input:mark,left:0,top:40}]).png().toBuffer(),rest=await plain("#ffd21f",300).png().toBuffer();
  const whole=path.join(tmpdir(),"addr-mock-joined-"+process.pid+".png");
  try {
    assert.deepEqual(await join([top,rest],whole),{height:800,repeats:false});
    const {data,info}=await sharp(whole).removeAlpha().raw().toBuffer({resolveWithObject:true}),at=y=>[...data.subarray(y*info.width*3,y*info.width*3+3)];
    assert.deepEqual([info.height,at(0),at(45),at(499),at(500),at(799)],[800,[255,255,255],[28,26,69],[255,255,255],[255,210,31],[255,210,31]]);
    assert.equal((await join([top,rest,top],whole)).repeats,true);
    assert.equal((await join([rest,rest],whole)).repeats,false,"Two plain pieces are only plain");
  } finally { rmSync(whole,{force:true}); }

  // A screen that is wrong is opened once more by itself, and only stays wrong if it is wrong again. When most are wrong there is no second look.
  const {looks}=await import("./mock/lib/looks.mjs"),log=console.log;
  let open=0,most=0;
  const seen=[],look=async ({name,wrong})=>{most=Math.max(most,++open);seen.push(name+(open>1 ? "" : " alone"));await new Promise(done=>setTimeout(done,5));open--;return {name,faults:seen.filter(s=>s.startsWith(name)).length<=wrong ? ["slow"] : []};};
  console.log=()=>{};
  try {
    const all=await looks([{name:"a",wrong:0},{name:"b",wrong:1},{name:"c",wrong:2},{name:"d",wrong:0}],look);
    assert.equal(most,3);
    assert.deepEqual(seen.slice(4),["b alone","c alone"]);
    assert.deepEqual(Object.fromEntries(all.map(r=>[r.name,[r.faults,r.first]])),{a:[[],undefined],b:[[],["slow"]],c:[["slow"],["slow"]],d:[[],undefined]});
    let times=0;
    await looks(Array.from({length:41},()=>({})),async ()=>{times++;return {faults:["broken"]};});
    assert.equal(times,41);
  } finally { console.log=log; }

  // What a rig sends back is small: bundles of a few MB, with the wrong ones whole and nothing twice.
  const shots=path.join(work,"shots"),sent=path.join(work,"sent"),noise=async (file,height)=>sharp({create:{width:90,height,channels:3,background:"#fff",noise:{type:"gaussian",mean:128,sigma:60}},limitInputPixels:false}).png().toFile(path.join(shots,file));
  mkdirSync(shots,{recursive:true});
  await noise("one.png",300);await noise("two.png",70001);writeFileSync(path.join(shots,"three.png"),"not a picture");
  const list=(file,...faults)=>({name:file,file,faults}),kept=(name,results,...rest)=>{writeFileSync(path.join(shots,"results.json"),JSON.stringify(results));return execFileSync(process.execPath,["scripts/mock/keep.mjs",name,shots,sent,...rest],{encoding:"utf8"});};
  assert.match(kept("first",[list("one.png")]),/Kept 1 results, 0 wrong, and 1 pictures in 1 bundles/);
  assert.match(kept("all",[list("one.png","bad"),list("two.png"),list("three.png"),{name:"none",faults:["no picture"]}],"first"),/No picture kept for three\.png[^]*Kept 4 results, 2 wrong, and 1 pictures in 1 bundles/);
  const held=bundle=>execFileSync("tar",["-tf",path.join(sent,bundle)],{encoding:"utf8"}).trim();
  assert.deepEqual([held("first-pictures-01.tar"),held("all-pictures-01.tar"),readdirSync(path.join(sent,"all-wrong"))],["one.jpg","two.jpg",["one.jpg"]]);
  assert.equal((await sharp(path.join(sent,"all-wrong/one.jpg")).metadata()).width,90);
  await noise("one-pressed.png",80);
  assert.match(kept("more",[{...list("one.png"),more:["one-pressed.png"]}]),/Kept 1 results, 0 wrong, and 2 pictures in 1 bundles/);
  assert.match(kept("again",[{...list("one.png"),more:["one-pressed.png"]},list("two.png")],"more"),/and 1 pictures in 1 bundles/);

  // What a phone does differently is still a list of words and presses.
  const {screens}=await import("./mock/check.mjs");
  for (const {name,phone} of await screens()) for (const key of Object.keys(phone ?? {})) assert(["seen","act"].includes(key) && Array.isArray(phone[key]),name);
} finally { rmSync(work,{recursive:true,force:true}); }

// It can't ship. The public site refuses to build with it on, and no page of either site reads anything of it.
const config=on=>spawnSync(process.execPath,["--experimental-strip-types","--input-type=module","-e",'import fs from "node:fs";import path from "node:path";import {createRequire} from "node:module";const {build}=createRequire(process.cwd()+"/package.json")("esbuild");const {outputFiles}=await build({entryPoints:["next.config.ts"],bundle:true,write:false,format:"esm",platform:"node",packages:"external"});await import("data:text/javascript,"+encodeURIComponent(outputFiles[0].text));'],
  {encoding:"utf8",env:{PATH:process.env.PATH,HOME:process.env.HOME,...on}});
assert.equal(config({ADDR_PUBLIC:"1"}).status,0);
assert.match(config({ADDR_PUBLIC:"1",ADDR_MOCK:"1"}).stderr,/Made-up data can't go in the public site/);
const source=folder=>readdirSync(folder,{recursive:true}).filter(f=>/\.(?:tsx?|mjs)$/.test(f)).map(f=>path.join(folder,f));
for (const file of [...source("src"),...source("scripts/public"),...source("cmd")]) assert.doesNotMatch(readFileSync(file,"utf8"),/from "[^"]*(?:scripts\/)?mock\/|\.mock\//,file);
for (const file of ["Taskfile.public.yml","Dockerfile","deploy/deephost/Dockerfile"]) assert.doesNotMatch(readFileSync(file,"utf8"),/ADDR_MOCK|\.mock/,file);
assert.match(readFileSync(".gitignore","utf8"),/^\/\.mock\/$/m);
assert.match(readFileSync(".dockerignore","utf8"),/^\.mock$/m);
// The run on Cuttlefish starts by hand only and is given no secrets: this repo is public.
const run=readFileSync("deploy/cuttlefish/mock-browser.yaml","utf8");
assert.deepEqual(run.match(/^ *(?:- )?kind: .*$/gm).map(line=>line.trim()),["kind: Workflow","- kind: manual"]);
assert.doesNotMatch(run,/secretRef|\$\{\{/);
assert.match(run,/^ *sh deploy\/cuttlefish\/mock-browser\.sh$/m);
console.log("mock environment tests passed");
