// Fills the mock copy's data folder. Each file in scripts/mock/data makes one kind of data, in the order of its name:
//   export const about="what it makes";
//   export async function build({root,data,extra,run,python,world,env}) {}
// `data("a","b")` is a path in the mock data folder and makes its parent folders. `extra(file)` gives a path outside
// data/ and has it removed on a reset. `python(module,args)` runs one of addr's own tools inside the copy.
import { execFile } from "node:child_process";
import { existsSync,mkdirSync,readFileSync,readdirSync,writeFileSync } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import { home,root } from "./copy.mjs";
import { data as folder,env } from "./env.mjs";
import * as world from "./world.mjs";

const execute=promisify(execFile);
const list=new URL("data/",import.meta.url);
const state=path.join(home,"seeded.json");
export const builders=()=>readdirSync(list).filter(file=>file.endsWith(".mjs")).sort();
const read=()=>existsSync(state) ? JSON.parse(readFileSync(state,"utf8")) : {done:{},extra:[]};

export async function seed({only,again=false,say=console.log}={}) {
  const saved=read(),day=new Date().toISOString().slice(0,10);
  const version=world.sha([import.meta.url && readFileSync(new URL("world.mjs",import.meta.url)),day].join("\n"));
  for (const file of builders()) {
    const name=file.replace(/^\d+-|\.mjs$/g,"");
    if (only?.length && !only.includes(name)) continue;
    const mark=world.sha(version+readFileSync(new URL(file,list)));
    // Dates run back from today, so data made on another day is made again.
    if (!again && !only?.length && saved.done[file]===mark) continue;
    const {about,build}=await import(new URL(file,list));
    const began=Date.now();
    const kept=[];
    const run=async (program,args,options={})=>(await execute(program,args,{cwd:root,env:env(),maxBuffer:64*1024*1024,...options})).stdout;
    await build({
      root,world,env,run,
      data:(...parts)=>{const at=folder(...parts);mkdirSync(path.dirname(at),{recursive:true});return at;},
      extra:at=>{kept.push(at);const to=path.join(root,at);mkdirSync(path.dirname(to),{recursive:true});return to;},
      python:(module,args=[],options)=>run(path.join(root,"scripts/ml/.venv/bin/python"),["-m",module,...args],options),
    });
    saved.done[file]=mark;saved.extra=[...new Set([...saved.extra,...kept])];
    writeFileSync(state,JSON.stringify(saved));
    say("  made "+about+" ("+((Date.now()-began)/1000).toFixed(1)+" s)");
  }
}
