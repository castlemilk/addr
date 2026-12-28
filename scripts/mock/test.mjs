// Runs every test addr has and prints one table. Tests that need no data run in the repo. Tests that need addr running,
// or scenes and reports to read, run inside the mock copy, so real reviews and records are never touched.
//   node scripts/mock/test.mjs [--quick]     --quick leaves out Python and the public build
import { spawn } from "node:child_process";
import { closeSync,cpSync,existsSync,mkdirSync,openSync,readFileSync,readdirSync,rmSync,writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import path from "node:path";
import { prepare,start } from "./cli.mjs";
import { claim,home,repo,root } from "./copy.mjs";
import { env,webEnv } from "./env.mjs";

const quick=process.argv.includes("--quick"),logs=path.join(home,"logs/tests"),node=process.execPath,python=path.join(repo,"scripts/ml/.venv/bin/python");
claim();mkdirSync(logs,{recursive:true}); // Its logs go in the copy's folder, so it takes the folder first.
// These hold real addresses or a real photograph's fingerprint, so made-up data can't answer them.
const real={"test-scene-address-api":"checks real addresses","test-address-resolution-api":"checks real addresses","test-record-chat-feedback-ring":"checks a real, sealed preview"};
// The same clean start as the mock environment, without what turns it on: these tests set their own.
const offline=()=>{const all=env();for (const key of Object.keys(all)) if (/^(?:ADDR_|NEXT_PUBLIC_|GEO_|SERVER_|APP_URL|NODE_OPTIONS|PWD)/.test(key)) delete all[key];return all;};
const results=[];

function run(group,name,program,args,{cwd=repo,use=offline(),read}={}) {
  return new Promise(done=>{
    const file=path.join(logs,(group+"-"+name).replace(/[^a-zA-Z0-9.]+/g,"-")+".log"),log=openSync(file,"w"),began=Date.now();
    const child=spawn(program,args,{cwd,env:use,stdio:["ignore",log,log]});
    const end=code=>{
      closeSync(log);
      const text=readFileSync(file,"utf8"),skipped=/^SKIP /m.test(text) ? text.match(/^SKIP .*/m)[0].slice(5) : null;
      results.push({group,name,ok:code===0,seconds:Math.round((Date.now()-began)/100)/10,...(skipped && {skipped}),...(read?.(text)),log:file});
      if (code!==0) console.log("  ✗ "+group+": "+name+"   see "+file);
      done(code===0);
    };
    // A test that hangs is a failure, not a reason to wait all day.
    const wait=setTimeout(()=>child.kill("SIGKILL"),group==="Python" || group==="Go" ? 20*60e3 : 5*60e3);
    child.once("error",()=>end(1));child.once("close",code=>{clearTimeout(wait);end(code);});
  });
}
async function each(jobs,at) {const left=[...jobs];await Promise.all(Array.from({length:at},async ()=>{for (let job;(job=left.shift());) await job();}));}
const cores=Math.max(2,availableParallelism()-1);
const count=text=>{const at=word=>Number(text.match(new RegExp("(\\d+) "+word))?.[1] ?? 0);return {counts:{passed:at("passed"),failed:at("failed"),skipped:at("skipped"),errors:at("errors?\\b")}};};

console.log("Go, types and lint…");
const next="node_modules/next/dist/bin/next",bins="node_modules/.bin/";
await run("Types","page types",node,[next,"typegen"],{use:offline()});
await each([
  ()=>run("Go","go vet","go",["vet","./..."],{use:{...process.env}}),
  ()=>run("Go","go test","go",["test","./..."],{use:{...process.env,DATABASE_URL:"",ANNOTATION_TOKEN:""}}),
  ()=>run("Types","tsc",bins+"tsc",["--noEmit"]),
  ()=>run("Lint","eslint",bins+"eslint",[]),
  // Faults only, like a name that doesn't exist. `task lint` also lists matters of style.
  ()=>run("Lint","ruff, faults",python,["-m","ruff","check","--select","E9,F632,F702,F706,F811,F821,F822,F823","scripts/ml","scripts/suburbs","scripts/mock"]),
],2);

console.log("Web tests…");
const list=folder=>readdirSync(path.join(repo,folder)).filter(name=>/^test-.*\.(?:mjs|ts)$|\.test\.mjs$/.test(name)).sort().map(name=>path.join(folder,name));
const web=["scripts","src/lib/annotations","apps/mcp-crm"].flatMap(list).filter(file=>!file.endsWith("test-server.mjs")),name=file=>path.basename(file).replace(/\.(?:mjs|ts)$/,"");
const live=file=>/process\.env\.APP_URL|needsData|missingData/.test(readFileSync(path.join(repo,file),"utf8"));
await each(web.filter(file=>!live(file)).map(file=>async ()=>{
  if (!file.endsWith(".ts")) return run("Web",name(file),node,[...(file.includes("scripts/") ? [] : ["--test"]),file]);
  // These two are written for a bundler.
  const out=".run/"+name(file)+".cjs";
  if (await run("Web",name(file)+" bundle",bins+"esbuild",[file,"--bundle","--platform=node","--format=cjs","--packages=external","--outfile="+out])) await run("Web",name(file),node,[out]);
}),cores);

if (!quick) {
  console.log("Python tests…");
  if (!existsSync(python)) results.push({group:"Python",name:"pytest",ok:false,note:"Set up the Python tools first: task setup:ml"});
  else {
    const files=readdirSync(path.join(repo,"scripts/ml/tests")).filter(f=>/^test_.*\.py$/.test(f)).map(f=>"scripts/ml/tests/"+f),parts=Math.min(cores,4);
    const threads={OMP_NUM_THREADS:"1",OPENBLAS_NUM_THREADS:"1",VECLIB_MAXIMUM_THREADS:"1"};
    await each(Array.from({length:parts},(_,i)=>()=>run("Python","part "+(i+1)+" of "+parts,python,["-m","pytest","-q","-rfEs","-p","no:cacheprovider",...files.filter((_,n)=>n%parts===i)],{use:{...offline(),...threads},read:count})),parts);
  }
}

console.log("addr on mock data…");
const stop=await start({production:true,quiet:true});
try {
  await run("Screens","every screen and what it reads",node,["scripts/mock/check.mjs"],{use:{...process.env},read:text=>({note:text.match(/\d+ of \d+ screens.*/)?.[0]})});
  // One at a time: they save and undo reviews of the same scenes.
  for (const file of web.filter(live)) {
    if (real[name(file)]) results.push({group:"With addr running",name:name(file),ok:true,skipped:real[name(file)]+", so run it on the computer that has them"});
    else await run("With addr running",name(file),node,[file],{cwd:root,use:env()});
  }
  await run("With addr running","test_roof_feedback_patch_mcp",python,["scripts/test_roof_feedback_patch_mcp.py"],{cwd:root,use:{...env(),ADDR_APP_URL:env().APP_URL}});
} finally { await stop(); }

if (!quick) {
  console.log("The public site…");
  await prepare();
  const open=()=>{const all=webEnv();for (const key of Object.keys(all)) if (/^(?:ADDR_|NEXT_PUBLIC_|GEO_|SERVER_)/.test(key)) delete all[key];return {...all,ADDR_PUBLIC:"1",ADDR_COMMIT:"000000000000"};};
  // The copy sits inside the repo, so Next puts its server that many folders down. A repo of its own has it on top.
  const lift=()=>{
    const top=path.join(root,".next-public/standalone"),under=path.relative(repo,root);
    cpSync(path.join(top,under),top,{recursive:true,verbatimSymlinks:true,filter:file=>path.basename(file)!=="node_modules"});
    rmSync(path.join(top,under.split(path.sep)[0]),{recursive:true});
    return true;
  };
  await run("Public site","build",node,[next,"build"],{cwd:root,use:open()}) && lift() &&
    await run("Public site","package",node,["scripts/public/package.mjs"],{cwd:root,use:open()}) &&
    await run("Public site","open and closed pages",node,["scripts/verify-public.mjs"],{cwd:root,use:open()});
}

writeFileSync(path.join(home,"tests.json"),JSON.stringify(results,null,1));
console.log("\n"+["","passed","failed","left out"].map((t,i)=>t.padStart(i ? 9 : 0).padEnd(i ? 9 : 22)).join(""));
for (const group of [...new Set(results.map(r=>r.group))]) {
  const of=results.filter(r=>r.group===group),sum=key=>of.reduce((n,r)=>n+(r.counts?.[key] ?? 0),0),counted=of.some(r=>r.counts);
  const row=counted ? [sum("passed"),sum("failed")+sum("errors"),sum("skipped")] : [of.filter(r=>r.ok && !r.skipped).length,of.filter(r=>!r.ok).length,of.filter(r=>r.ok && r.skipped).length];
  console.log(group.padEnd(22)+row.map(n=>String(n).padStart(9)).join("")+(of.find(r=>r.note) ? "   "+of.find(r=>r.note).note : ""));
}
for (const r of results.filter(r=>r.skipped)) console.log("  left out: "+r.name+", "+r.skipped);
for (const r of results.filter(r=>!r.ok)) console.log("  failed: "+r.group+", "+r.name+"   "+(r.note ?? r.log));
console.log("\nLogs are in "+logs+". The screens in a browser: task mock:browser");
if (results.some(r=>!r.ok)) process.exitCode=1;
