// Runs the start script for Deephost against a stand-in for its storage: the news outlasts a restart, an unreadable
// bucket is never written over, and only a whole public archive is taken from it. No network and no real bucket.
import assert from "node:assert/strict";
import { spawn,spawnSync } from "node:child_process";
import { chmodSync,existsSync,mkdirSync,mkdtempSync,readFileSync,rmSync,writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { once } from "node:events";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as delay } from "node:timers/promises";
import { build } from "esbuild";

const root=mkdtempSync(path.join(os.tmpdir(),"addr-store-")),at=(...parts)=>path.join(root,...parts);
const archive=(file,word,id=0x61646472)=>{
  rmSync(file,{force:true});
  const db=new DatabaseSync(file);
  db.exec("PRAGMA application_id="+id+"; PRAGMA user_version=1; CREATE TABLE note(word TEXT)");
  db.prepare("INSERT INTO note VALUES(?)").run(word);
  db.close();
  return readFileSync(file);
};
const words=bytes=>{
  writeFileSync(at("look"),bytes);
  const db=new DatabaseSync(at("look"),{readOnly:true});
  try { return db.prepare("SELECT word FROM note").all().map(r=>r.word); } finally { db.close(); }
};

let kept=null,down=false,bucket=true,saves=0,child;
const server=createServer(async (q,s)=>{
  let body=[];for await (const part of q) body.push(part);
  body=Buffer.concat(body);
  const url=new URL(q.url,"http://x"),say=(code,data="")=>{s.writeHead(code);s.end(data);};
  if (url.pathname==="/token") {
    const form=new URLSearchParams(body.toString());
    assert.equal(form.get("subject_token"),"mounted identity");
    assert.equal(form.get("audience"),"//iam.example/provider");
    return say(200,JSON.stringify({access_token:"short-lived",expires_in:3600}));
  }
  assert.equal(q.headers.authorization,"Bearer short-lived");
  if (down) return say(503);
  if (!bucket) return say(404);
  if (q.method==="POST") {
    assert.equal(url.pathname,"/upload/storage/v1/b/dh-news/o");assert.equal(url.searchParams.get("name"),"updates.sqlite");
    kept=body;saves++;
    return say(200,"{}");
  }
  if (url.pathname==="/storage/v1/b/dh-news/o") return say(200,"{}");
  assert.equal(url.pathname+url.search,"/storage/v1/b/dh-news/o/updates.sqlite?alt=media");
  return kept ? say(200,kept) : say(404);
});
try {
  server.listen(0,"127.0.0.1");await once(server,"listening");
  const home="http://127.0.0.1:"+server.address().port;
  mkdirSync(at("app/bin"),{recursive:true});
  writeFileSync(at("identity"),"mounted identity\n");
  writeFileSync(at("credentials.json"),JSON.stringify({type:"external_account",audience:"//iam.example/provider",subject_token_type:"urn:ietf:params:oauth:token-type:jwt",
    token_url:home+"/token",credential_source:{file:at("identity"),format:{type:"text"}}}));
  writeFileSync(at("app/bin/geoserver"),"#!"+process.execPath+"\nsetInterval(()=>{},1000)");
  chmodSync(at("app/bin/geoserver"),0o755);
  writeFileSync(at("app/server.js"),`require("fs").writeFileSync(${JSON.stringify(at("site"))},require("fs").readFileSync(process.env.ADDR_UPDATES_DIR+"/updates.sqlite"));setInterval(()=>{},1000)`);
  // A refresh adds a word, and the check at the start takes out what today's rules hold back.
  writeFileSync(at("app/bin/news.cjs"),`const {DatabaseSync}=require("node:sqlite"),db=new DatabaseSync(process.env.ADDR_UPDATES_DIR+"/updates.sqlite");
    db.exec("PRAGMA journal_mode=WAL");
    if (process.argv[2]==="prune") { if (require("fs").existsSync(${JSON.stringify(at("no-check"))})) process.exit(1); db.exec("DELETE FROM note WHERE word='held'"); }
    else if (!db.prepare("SELECT 1 FROM note WHERE word='fresh'").get()) db.exec("INSERT INTO note VALUES('fresh')");
    db.close();`);
  archive(at("image-copy"),"image");
  let log="";
  const start=async (more={})=>{
    rmSync(at("live"),{recursive:true,force:true});rmSync(at("site"),{force:true});
    log="";
    child=spawn(process.execPath,[path.resolve("deploy/deephost/start.mjs")],{cwd:at("app"),stdio:["ignore","pipe","pipe"],
      env:{PATH:process.env.PATH,ADDR_NEWS_MINUTES:"0.005",ADDR_NEWS_WAIT_SECONDS:"1",ADDR_NEWS_COPY:at("image-copy"),ADDR_UPDATES_DIR:at("live"),
        DEEPHOST_OBJECT_STORE_NEWS:"dh-news",GOOGLE_APPLICATION_CREDENTIALS:at("credentials.json"),STORAGE_EMULATOR_HOST:home,...more}});
    for (const pipe of [child.stdout,child.stderr]) pipe.on("data",data=>{log+=data;});
    const ended=once(child,"exit").then(([code])=>code);
    for (let i=0;i<600 && !(existsSync(at("site")) && readFileSync(at("site")).length);i++) await delay(50);
    return {site:words(readFileSync(at("site"))),ended};
  };
  const until=async (test,what)=>{ for (let i=0;i<200;i++) { if (test()) return; await delay(50); } throw Error(what+"\n"+log); };
  const stop=async ended=>{ child.kill("SIGTERM");assert.equal(await ended,0); };

  // An empty bucket is filled, and unchanged news isn't sent again.
  let run=await start();
  assert.deepEqual(run.site,["image"]);
  await until(()=>kept,"The news wasn’t kept");
  await delay(1500);
  assert.equal(saves,1);
  await stop(run.ended);
  assert.deepEqual(words(kept),["image","fresh"]);
  // After a restart, the site opens with what was kept.
  run=await start();
  assert.deepEqual(run.site,["image","fresh"]);
  await stop(run.ended);
  // What today's rules hold back is gone before the site starts.
  kept=archive(at("made"),"held");
  run=await start();
  assert.deepEqual(run.site,[]);
  await stop(run.ended);
  // If that check fails, the kept copy isn't shown and isn't written over.
  const before=kept=archive(at("made"),"held");
  writeFileSync(at("no-check"),"");
  run=await start();
  assert.deepEqual(run.site,["image"]);
  await delay(1000);
  await stop(run.ended);
  assert.equal(kept,before);
  rmSync(at("no-check"));
  // A bucket that doesn't answer is left alone. When it does, this copy ends well, so the host starts one that reads it.
  kept=archive(at("made"),"older");saves=0;down=true;
  run=await start();
  assert.deepEqual(run.site,["image"]);
  await delay(1000);
  assert.equal(saves,0);
  down=false;
  assert.equal(await run.ended,0);
  assert.deepEqual(words(kept),["older"]);
  // Another archive, a damaged one or a missing bucket is never used or written over.
  for (const bad of [archive(at("made"),"full copy",1),Buffer.from("not an archive"),null]) {
    kept=bad;bucket=!!bad;saves=0;
    run=await start();
    assert.deepEqual(run.site,["image"]);
    await delay(500);
    await stop(run.ended);
    assert.equal(saves,0);assert.equal(kept,bad);
  }
  bucket=true;
  // With no bucket, nothing changes.
  run=await start({DEEPHOST_OBJECT_STORE_NEWS:""});
  assert.deepEqual(run.site,["image"]);
  await delay(500);
  await stop(run.ended);
  assert.doesNotMatch(log,/bucket/);

  // The real check runs on a public archive only.
  await build({entryPoints:["scripts/updates/cli.ts"],bundle:true,platform:"node",format:"cjs",packages:"external",outfile:at("news.cjs"),logLevel:"error"});
  mkdirSync(at("real"));
  const prune=open=>spawnSync(process.execPath,[at("news.cjs"),"prune"],{encoding:"utf8",env:{PATH:process.env.PATH,NODE_PATH:path.resolve("node_modules"),ADDR_UPDATES_DIR:at("real"),...open && {ADDR_PUBLIC:"1"}}});
  assert.equal(prune(true).status,0);
  assert.notEqual(prune(false).status,0);
  assert.match(readFileSync("deploy/deephost/Dockerfile","utf8"),/^COPY deploy\/deephost\/start\.mjs deploy\/deephost\/news-store\.mjs \.\/$/m);
  console.log("PASS news store: kept over a restart, checked first, and never written over unread");
} finally {
  child?.kill("SIGKILL");
  server.close();
  rmSync(root,{recursive:true,force:true});
}
