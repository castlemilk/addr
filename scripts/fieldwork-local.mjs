// Local-only property checks. Stop all three children on Ctrl-C or any exit.
// Never inherit a hosted workspace or its credentials in the development server.
import { spawn } from "node:child_process";
import { mkdir, stat } from "node:fs/promises";
import { createServer } from "node:net";
import path from "node:path";

process.umask(0o077);
const host = "127.0.0.1";
const store = path.resolve("data/fieldwork-local");
const ui = process.env.FIELDWORK_WEB_PORT || "3094";
const api = process.env.ADDR_PROPERTY_PORT || "18233";
const fw = process.env.ADDR_FIELDWORK_PORT || "18238";
const ports = [ui,api,fw];
if (process.env.ADDR_LOCAL_REGISTER_DIR) {
  const directory = path.resolve(process.env.ADDR_LOCAL_REGISTER_DIR);
  for (const filename of ["current.sqlite","street-frontages.sqlite","explore.sqlite"]) {
    const file = await stat(path.join(directory,filename)).catch(()=>null);
    if (!file?.isFile() || !file.size) throw Error("Incomplete local register. Check "+filename+" in "+directory);
  }
  process.env.ADDR_LOCAL_REGISTER_DIR = directory;
}
if (new Set(ports).size !== ports.length || ports.some(p=>!/^\d{1,5}$/.test(p) || +p<1 || +p>65535 || String(+p)!==p)) {
  throw Error("Choose three distinct loopback ports between 1 and 65535.");
}
// Fail before opening the database or starting a partially connected app.
for (const port of ports) {
  await new Promise((resolve,reject)=>{
    const probe = createServer();
    probe.once("error",err=>reject(new Error("Cannot listen on "+host+":"+port+" ("+err.code+").")));
    probe.listen(Number(port),host,()=>probe.close(resolve));
  });
}
await mkdir(store,{recursive:true,mode:0o700});
const env = {...process.env,ADDR_FIELDWORK_PORT:fw,ADDR_PROPERTY_PORT:api,
  NEXT_PUBLIC_FIELDWORK_PORT:fw,NEXT_PUBLIC_FIELDWORK_URL:"/annotations"};
for (const k of Object.keys(env)) {
  if (/^(?:ANNOTATION_|FIELDWORK_|DATABASE_URL|PGPASSWORD)/.test(k)) delete env[k];
}

const children = new Set();
let stopping = false;
function stop() {
  stopping = true;
  for (const child of children) child.kill("SIGTERM");
}
function start(program,args) {
  const child = spawn(program,args,{stdio:"inherit",env});
  children.add(child);
  child.once("error",err=>console.error(err.message));
  child.once("close",(code,signal)=>{
    children.delete(child);
    if (stopping) return;
    if (signal!=="SIGINT" && signal!=="SIGTERM") {
      console.error(program+" exited unexpectedly ("+(signal || code)+").");
      process.exitCode=1;
    }
    stop();
  });
}
process.once("SIGTERM",stop);
process.once("SIGINT",stop);
console.log("Fieldwork  http://"+host+":"+ui+"/annotations?properties=1");
console.log("SQLite     "+path.join(store,"checks.db"));
start("bin/fieldwork",["--listen",host+":"+fw,"--dev","--sqlite",path.join(store,"checks.db"),
  "--asset-dir",path.join(store,"assets")]);
start("bin/geoserver",["-properties-only","-bind",host,"-port",api]);
start(process.execPath,["node_modules/next/dist/bin/next","dev","--webpack","-H",host,"-p",ui]);
