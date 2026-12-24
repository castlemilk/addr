// Runs deploy/public/addr.sh in a temporary folder, with stand-ins for the website and the restart: a good release, a bad
// one, a way back, and the same for the suburb data. The real package is started by scripts/verify-public.mjs.
import assert from "node:assert/strict";
import { execFileSync,spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,readlinkSync,rmSync,writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const deploy="deploy/public",read=file=>readFileSync(path.join(deploy,file),"utf8");
const unit=name=>read(name+".service");
for (const name of ["addr-property","addr-web","addr-news","addr-backup"]) {
  assert.match(unit(name),/^User=addr$/m);
  assert.match(unit(name),/^Environment=.*\bADDR_PUBLIC=1\b/m);
}
for (const file of readdirSync(deploy)) {
  // A preview skips the launch check, so a server never runs as one.
  assert.doesNotMatch(read(file),/ADDR_PUBLIC_PREVIEW/,file);
  assert.doesNotMatch(read(file),/(?:password|secret|token|api_?key)\s*[=:]/i,file);
}
assert.match(unit("addr-web"),/HOSTNAME=localhost/);
assert.match(unit("addr-web"),/ExecStartPre=.*check\.cjs/);
// The privacy page says requests aren't kept.
const [settings,site]=read("Caddyfile").split(/^addr\.example/m);
assert.match(settings,/exclude http\.log\.error http\.handlers\.reverse_proxy/);
assert.doesNotMatch(site,/^\s*log\b/m);

if (process.platform!=="linux") {
  console.log("SKIP addr.sh: it runs on a Linux server, and this is "+process.platform);
  process.exit(0);
}
const root=mkdtempSync(path.join(os.tmpdir(),"addr-server-")),srv=path.join(root,"srv"),log=path.join(root,"restarts");
const env={PATH:path.dirname(process.execPath)+":/usr/bin:/bin",ADDR_ROOT:srv,ADDR_RESTART:"touch "+log,ADDR_TRIES:"1"};
const addr=(...args)=>{
  const {status,stdout,stderr}=spawnSync("bash",[deploy+"/addr.sh",...args],{env,encoding:"utf8"});
  return {status,text:stdout+stderr};
};
// `well` says whether this release's own check passes. It fails for any data file that holds the word broken.
const pack=(id,well=true)=>{
  const name="addr-public-"+id,at=path.join(root,"made",name);
  mkdirSync(path.join(at,"bin"),{recursive:true});
  writeFileSync(at+"/server.js","");
  writeFileSync(at+"/bin/check.cjs","process.exit(require('fs').readdirSync(process.argv[2]).includes('study') ? 1 : 0)");
  writeFileSync(at+"/bin/health.cjs",`const fs=require("fs"),at=process.env.ADDR_SUBURBS_DIR,{active}=JSON.parse(fs.readFileSync(at+"/current.json","utf8"));
    if (${!well} || fs.readFileSync(at+"/releases/"+active+".sqlite","utf8").includes("broken")) { console.error("- not well"); process.exit(1); }`);
  execFileSync("tar",["-czf",path.join(root,name+".tar.gz"),"-C",path.join(root,"made"),name]);
  return path.join(root,name+".tar.gz");
};
const data=body=>{
  const file=path.join(root,createHash("sha256").update(body).digest("hex")+".sqlite");
  writeFileSync(file,body);
  return file;
};
const live=()=>readlinkSync(srv+"/current"),active=()=>JSON.parse(readFileSync(srv+"/data/suburbs/current.json","utf8")).active;
const version=file=>path.basename(file,".sqlite");
try {
  const [a,b,bad]=[pack("a".repeat(12)),pack("b".repeat(12)),pack("c".repeat(12),false)];
  const [one,two,broken]=[data("one"),data("two"),data("broken")];

  assert.equal(addr("data",one).status,0);
  assert.equal(addr("install",a).status,0);
  assert.equal(live(),"releases/addr-public-"+"a".repeat(12));
  assert(existsSync(log));
  assert.equal(addr("rollback").status,1);

  assert.equal(addr("install",b).status,0);
  assert.equal(addr("rollback").status,0);
  assert.equal(live(),"releases/addr-public-"+"a".repeat(12));
  assert.equal(addr("rollback").status,0);
  assert.equal(live(),"releases/addr-public-"+"b".repeat(12));

  // A release that doesn't answer is taken back out.
  const failed=addr("install",bad);
  assert.equal(failed.status,1);
  assert.match(failed.text,/Back on addr-public-b/);
  assert.equal(live(),"releases/addr-public-"+"b".repeat(12));
  // And the way back is still to the last good one.
  assert.equal(addr("rollback").status,0);
  assert.equal(live(),"releases/addr-public-"+"a".repeat(12));

  assert.equal(addr("data",two).status,0);
  assert.equal(active(),version(two));
  assert.equal(addr("data",broken).status,1);
  assert.equal(active(),version(two));
  assert.equal(addr("data","back").status,0);
  assert.equal(active(),version(one));
  const cut=path.join(root,"f".repeat(64)+".sqlite");
  writeFileSync(cut,"half");
  assert.match(addr("data",cut).text,/isn't whole/);
  assert.equal(active(),version(one));

  // The flood study beside the data stops an install before anything changes.
  mkdirSync(srv+"/data/study");
  assert.equal(addr("install",b).status,1);
  assert.equal(live(),"releases/addr-public-"+"a".repeat(12));
  assert.equal(addr("install","/tmp/anything.tar.gz").status,1);
  console.log("PASS public server: installs, ways back and data changes, and a bad one undoes itself");
} finally { rmSync(root,{recursive:true,force:true}); }
