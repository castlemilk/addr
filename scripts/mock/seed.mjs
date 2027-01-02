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
const called=file=>file.replace(/^\d+-|\.mjs$/g,"");
const list=new URL("data/",import.meta.url);
const state=path.join(home,"seeded.json");
export const builders=()=>readdirSync(list).filter(file=>file.endsWith(".mjs")).sort();
const text=folder=>readdirSync(folder,{withFileTypes:true}).filter(entry=>entry.isFile()).map(entry=>readFileSync(new URL(entry.name,folder),"utf8")).join("\n");
const read=()=>existsSync(state) ? JSON.parse(readFileSync(state,"utf8")) : {done:{},extra:[]};

export async function seed({only,again=false,say=console.log}={}) {
  const saved=read(),names=only?.filter(name=>!name.startsWith("--")) ?? [];
  // Dates run back from the day the data was made, so it is made again once it is a day old, before homes drop off the list and the week moves on.
  const old=again || !(Date.now()-saved.made<864e5);
  const shared=world.sha([readFileSync(new URL("world.mjs",import.meta.url),"utf8"),text(new URL("lib/",import.meta.url)),
    ...readdirSync(list).filter(file=>file.endsWith(".py")).sort().map(file=>readFileSync(new URL(file,list),"utf8"))].join("\n"));
  const unknown=names.filter(name=>!builders().some(file=>called(file)===name));
  if (unknown.length) throw Error("No mock data is called "+unknown.join(", ")+". There is "+builders().map(called).join(", ")+".");
  let rest=old; // Later data is worked out from earlier data, so everything after a change is made again.
  for (const file of builders()) {
    const mark=world.sha(shared+readFileSync(new URL(file,list),"utf8"));
    rest||=names.includes(called(file)) || saved.done[file]!==mark;
    if (!rest) continue;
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
    saved.done[file]=mark;saved.made=old || !saved.made ? Date.now() : saved.made;saved.extra=[...new Set([...saved.extra,...kept])];
    writeFileSync(state,JSON.stringify(saved));
    say("  made "+about+" ("+((Date.now()-began)/1000).toFixed(1)+" s)");
  }
}
