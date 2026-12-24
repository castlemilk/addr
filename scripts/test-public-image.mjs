// Checks the image setup in deploy/deephost without building it: what data may go in, and that the start script runs
// both services, keeps the news going and stops when either one does. Stand-ins take the place of the real programs.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { chmodSync,existsSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { build } from "esbuild";
import { news,release } from "./public-fixture.mjs";

const docker=readFileSync("deploy/deephost/Dockerfile","utf8"),steps=docker.replaceAll(/^#.*$/gm,"");
const last=steps.slice(steps.lastIndexOf("\nFROM "));
assert.match(last,/^USER 10001:10001$/m);
assert.match(last,/HOSTNAME=0\.0\.0\.0/);
// Neither setting may be built in. A preview or a trial is always someone's choice when they start it.
assert.doesNotMatch(steps,/ADDR_PUBLIC_(?:PREVIEW|TRIAL)/);
assert.doesNotMatch(readFileSync("deploy/deephost/start.mjs","utf8"),/ADDR_PUBLIC_(?:PREVIEW|TRIAL)/);
const node=readFileSync(".nvmrc","utf8").trim();
// The last stage is the only one for the server's kind of processor, and it runs nothing while it is built.
assert.equal(steps.match(/^FROM --platform=\$BUILDPLATFORM /gm).length,2);
assert.doesNotMatch(last,/^RUN /m);
for (const [,image] of steps.matchAll(/^FROM (?:--\S+ )?(node:\S+)/gm)) assert.equal(image,"node:"+node+"-slim","The image and .nvmrc use the same Node");
const go=/^go (\d+\.\d+)/m.exec(readFileSync("go.mod","utf8"))[1];
assert(steps.includes(" golang:"+go+"-alpine "),"The image builds with go.mod's Go");
// The repo goes in as committed files, so a private file in the folder can't. The data comes from a folder of its own.
const task=readFileSync("Taskfile.public.yml","utf8").split("\n  image:")[1].split("\n  start:")[0];
assert.match(task,/git archive --format=tar HEAD \| docker build/);
assert.match(task,/--build-context data=dist\/public\/image-data /);
assert.match(steps,/COPY --from=data \. \/addr\/public-data\nRUN cd \/addr && node bin\/check\.cjs public-data/);

const root=mkdtempSync(path.join(os.tmpdir(),"addr-image-")),at=(...parts)=>path.join(root,...parts);
let child;
try {
  release(at("full"));
  const {outputFiles}=await build({stdin:{resolveDir:process.cwd(),loader:"ts",contents:`
    export { publish } from "./scripts/public/release";
    export { gather } from "./scripts/public/image";
    export { batch } from "./scripts/updates/normalize";
    export { store,previous,writer } from "./scripts/updates/storage";
    export { resolveTarget } from "./src/lib/updates/scope";`},bundle:true,write:false,format:"cjs",platform:"node",packages:"external"});
  const loaded={exports:{}};
  new Function("module","exports","require",outputFiles[0].text)(loaded,loaded.exports,createRequire(path.resolve("package.json")));
  const {publish,gather}=loaded.exports;
  const {version}=await publish(at("full"),at("suburbs"));
  Object.assign(process.env,{ADDR_PUBLIC:"1",ADDR_SUBURBS_DIR:at("suburbs"),ADDR_UPDATES_DIR:at("updates")});
  news(loaded.exports);
  writeFileSync(at("suburbs","note.txt"),"something else in the folder");
  assert.deepEqual(await gather(at("suburbs"),at("updates"),at("data")),{active:version,places:3,news:{notices:2,sources:2,failed:0}});
  const files=readdirSync(at("data"),{recursive:true,withFileTypes:true}).filter(e=>e.isFile()).map(e=>path.relative(at("data"),path.join(e.parentPath,e.name))).sort();
  assert.deepEqual(files,["suburbs/current.json","suburbs/releases/"+version+".sqlite","updates/updates.sqlite"]);
  assert.deepEqual(await gather(at("suburbs"),at("nowhere"),at("data")),{active:version,places:3,news:null});
  // The full release has addresses in it. It is refused by its record, whatever it is called.
  const {createHash}=await import("node:crypto"),full=readFileSync(at("full/releases",readdirSync(at("full/releases"))[0]));
  const name=createHash("sha256").update(full).digest("hex");
  mkdirSync(at("renamed/releases"),{recursive:true});
  writeFileSync(at("renamed/releases",name+".sqlite"),full);
  writeFileSync(at("renamed/current.json"),JSON.stringify({active:name}));
  await assert.rejects(gather(at("renamed"),at("updates"),at("no")),/full release/);
  writeFileSync(at("renamed/releases",name+".sqlite"),full.subarray(0,5000));
  await assert.rejects(gather(at("renamed"),at("updates"),at("no")),/isn’t whole/);
  mkdirSync(at("private"));
  writeFileSync(at("private/updates.sqlite"),readFileSync(at("suburbs/releases",version+".sqlite")));
  await assert.rejects(gather(at("suburbs"),at("private"),at("no")),/public site’s news/);

  // The start script, with small programs that only note how they were started.
  mkdirSync(at("app/bin"),{recursive:true});
  const note=name=>`require("fs").writeFileSync(${JSON.stringify(at("ran-"+name))},JSON.stringify([process.pid,process.env.PORT??null,process.argv.slice(2)]));`;
  writeFileSync(at("app/bin/geoserver"),"#!"+process.execPath+"\n"+note("service")+"setInterval(()=>{},1000)");
  chmodSync(at("app/bin/geoserver"),0o755);
  writeFileSync(at("app/server.js"),note("site")+"setInterval(()=>{},1000)");
  writeFileSync(at("app/bin/news.cjs"),note("news")+"process.exitCode=1");
  const start=()=>{
    for (const name of ["service","site","news"]) rmSync(at("ran-"+name),{force:true});
    child=spawn(process.execPath,[path.resolve("deploy/deephost/start.mjs")],{cwd:at("app"),stdio:"ignore",
      env:{PATH:process.env.PATH,PORT:"8080",ADDR_NEWS_MINUTES:"0.005",ADDR_NEWS_COPY:at("news-copy"),ADDR_UPDATES_DIR:at("live")}});
    return new Promise(done=>child.on("exit",(code,signal)=>done(code ?? signal)));
  };
  const ran=async name=>{
    for (let i=0;i<100;i++) {
      if (existsSync(at("ran-"+name))) try { return JSON.parse(readFileSync(at("ran-"+name),"utf8")); } catch { /* Half written. */ }
      await delay(50);
    }
    throw Error(name+" wasn’t started");
  };
  const gone=pid=>{try { process.kill(pid,0); return false; } catch { return true; }};
  writeFileSync(at("news-copy"),"from the image");
  let ended=start();
  const [service,site]=[await ran("service"),await ran("site")];
  assert.deepEqual(service.slice(1),[null,["-port","8087"]],"The suburb service keeps its own port");
  assert.equal(site[1],"8080");
  assert.equal(readFileSync(at("live/updates.sqlite"),"utf8"),"from the image");
  // A failed round of news changes nothing, and the next one still comes.
  const first=await ran("news");
  assert.deepEqual(first[2],["refresh","--due"]);
  rmSync(at("ran-news"));
  assert.notEqual((await ran("news"))[0],first[0]);
  child.kill("SIGTERM");
  assert.equal(await ended,0);
  assert(gone(service[0]) && gone(site[0]),"Both services stop with it");

  // Later news isn't replaced by the image's copy, and one service stopping ends the whole copy with an error.
  writeFileSync(at("live/updates.sqlite"),"newer");
  for (const name of ["service","site"]) {
    ended=start();
    const both={service:await ran("service"),site:await ran("site")};
    process.kill(both[name][0],"SIGKILL");
    assert.equal(await ended,1,name);
    assert(gone(both.service[0]) && gone(both.site[0]));
  }
  assert.equal(readFileSync(at("live/updates.sqlite"),"utf8"),"newer");
  console.log("PASS public image: only the public data goes in, and the start script runs, renews and stops as one");
} finally {
  child?.kill("SIGKILL");
  rmSync(root,{recursive:true,force:true});
}
