process.removeAllListeners("warning"); // Node still calls its own SQLite an experiment.
// addr on made-up data. See docs/local-mock.md.
//   node scripts/mock/cli.mjs start     run addr on mock data until Ctrl-C (add --build for the production build)
//   node scripts/mock/cli.mjs seed      make the data only (add a name to make that and all after it again: seed scenes)
//   node scripts/mock/cli.mjs reset     throw the mock data away and make it again (add --all to remove the whole copy)
//   node scripts/mock/cli.mjs run -- …  run any command inside the copy
import { spawn,spawnSync } from "node:child_process";
import { existsSync,mkdirSync,openSync,rmSync,watch } from "node:fs";
import { createServer } from "node:net";
import path from "node:path";
import { buildSync } from "esbuild";
import { claim,clear,home,repo,root,sync } from "./copy.mjs";
import { app,env,ports,webEnv } from "./env.mjs";
import { seed } from "./seed.mjs";

const [command="start",...args]=process.argv.slice(2);

function need() {
  if (!existsSync(path.join(repo,"node_modules/next"))) throw Error("Install addr's packages first: pnpm install");
  if (!existsSync(path.join(repo,"scripts/ml/.venv/bin/python"))) throw Error("Set up addr's Python tools first: task setup:ml");
}
/** Go programs are built inside the copy, from the copy's source. */
function build(name,from) {
  const done=spawnSync("go",["build","-trimpath","-o","bin/"+name,from],{cwd:root,env:{...env(),...proxies()},stdio:"inherit"});
  if (done.status) throw Error("Couldn't build "+from);
}
// Go fetches its listed modules once. Nothing else runs with a way out.
const proxies=()=>Object.fromEntries(["HTTP_PROXY","HTTPS_PROXY","NO_PROXY","ALL_PROXY"].flatMap(key=>[key,key.toLowerCase()]).map(key=>[key,process.env[key] ?? ""]));

export async function prepare() {
  need();claim();
  sync();
  spawnSync(process.execPath,["scripts/copy-maplibre-worker.mjs"],{cwd:root});
  build("geoserver","./cmd/server");build("fieldwork","./cmd/annotation-server");
  buildSync({absWorkingDir:root,entryPoints:["scripts/property-evidence.ts"],bundle:true,platform:"node",format:"cjs",external:["sharp"],outfile:path.join(root,"bin/property-evidence.cjs"),logLevel:"warning"});
  await seed();
}

const free=port=>new Promise((resolve,reject)=>{
  const probe=createServer();
  probe.once("error",()=>reject(Error("Port "+port+" is in use. Stop what uses it, or set MOCK_WEB_PORT, MOCK_GEO_PORT or MOCK_FIELDWORK_PORT.")));
  probe.listen(Number(port),"127.0.0.1",()=>probe.close(resolve));
});
const answers=async (url,child)=>{
  for (let n=0;n<300;n++) {
    if (child.exitCode!=null) throw Error("A program stopped before it was ready. Its log is in "+path.join(home,"logs"));
    if (await fetch(url).then(r=>r.status<500 || r.status===503,()=>false)) return;
    await new Promise(done=>setTimeout(done,200));
  }
  throw Error(url+" didn't answer in a minute.");
};

/** Starts the property service, Fieldwork and the site. Returns a function that stops them. */
export async function start({production=false,quiet=false}={}) {
  await prepare();
  for (const port of Object.values(ports)) await free(port);
  mkdirSync(path.join(home,"logs"),{recursive:true});
  let stopping=false,ready=false;
  const children=[],next=["node_modules/next/dist/bin/next"];
  const stop=async ()=>{stopping=true;for (const signal of signals) process.off(signal,cut);for (const child of children) if (child.exitCode==null) {try {process.kill(-child.pid,"SIGTERM");} catch { child.kill(); }} await new Promise(done=>setTimeout(done,300));};
  // Each program is in a group of its own, so Ctrl-C reaches only this one. It has to stop them, even halfway through starting.
  const signals=["SIGINT","SIGTERM"],cut=()=>stop().then(()=>process.exit(ready && !quiet ? 0 : 130));
  for (const signal of signals) process.once(signal,cut);
  const go=(name,program,list,use=env())=>{
    const log=quiet || name!=="site" ? openSync(path.join(home,"logs",name+".log"),"w") : "inherit";
    const child=spawn(program,list,{cwd:root,env:use,stdio:["ignore",log,log],detached:true});
    children.push(child);
    child.once("exit",code=>{if (!stopping && ready) {console.error("\nThe "+name+" stopped by itself"+(code==null ? "" : " with code "+code)+", so everything is stopping. Its log is in "+path.join(home,"logs")+".");stop().then(()=>process.exit(1));}});
    return child;
  };
  try {
    mkdirSync(path.join(root,"data/fieldwork-local/assets"),{recursive:true});
    const geo=go("service","bin/geoserver",["-bind","127.0.0.1","-port",ports.geo,"-db","data/australia_geo.db","-tiles","data/australia_tiles.mbtiles","-crm-noauth"]);
    const field=go("fieldwork","bin/fieldwork",["--listen","127.0.0.1:"+ports.fieldwork,"--dev","--sqlite","data/fieldwork-local/checks.db","--asset-dir","data/fieldwork-local/assets"]);
    if (production) {
      // Next's own notes from a development run. One that was stopped while writing them leaves half a file, and a build reads it.
      rmSync(path.join(root,".next/dev/types"),{recursive:true,force:true});
      const built=spawnSync(process.execPath,[...next,"build"],{cwd:root,env:webEnv(),stdio:quiet ? "ignore" : "inherit"});
      if (built.signal || built.status===130 || built.status===143) await cut();
      if (built.status!==0) throw Error("The build failed. `task mock -- --build` shows why.");
    }
    const site=go("site",process.execPath,[...next,production ? "start" : "dev","-H","127.0.0.1","-p",ports.web],webEnv());
    await Promise.all([answers("http://127.0.0.1:"+ports.geo+"/healthz",geo),answers("http://127.0.0.1:"+ports.fieldwork+"/healthz",field),answers(app+"/everything",site)]);
    ready=true;
  } catch (error) { await stop();throw error; }
  return stop;
}

async function main() {
  if (command==="reset") {
    clear(args.includes("--all"));
    if (args.includes("--all")) return console.log("Removed "+home);
    await prepare();
    return console.log("The mock data is fresh.");
  }
  if (command==="seed") {need();claim();sync();return seed({only:args,again:args.includes("--again")});}
  if (command==="run") {
    const [program,...rest]=args[0]==="--" ? args.slice(1) : args;
    const child=spawn(program,rest,{cwd:root,env:env(),stdio:"inherit"});
    return child.once("exit",code=>{process.exitCode=code ?? 1;});
  }
  if (command!=="start") throw Error("Use start, seed, reset or run.");
  await start({production:args.includes("--build")});
  // Saved work on a screen shows at once. Other changes are picked up at the next start.
  if (!args.includes("--build")) for (const folder of ["src","public"]) {let wait;watch(path.join(repo,folder),{recursive:true},()=>{clearTimeout(wait);wait=setTimeout(()=>{const changed=sync();if (changed.length) console.log("Copied "+changed.join(", "));},150);});}
  console.log("\n  addr on mock data   "+app+"\n  Every screen        "+app+"/everything\n  Fieldwork           "+app+"/annotations\n  Its files           "+home+"\n\n  Ctrl-C stops it. `task mock:reset` makes the data again.\n");
}
if (process.argv[1]?.endsWith("cli.mjs")) main().catch(error=>{console.error(error.message);process.exit(1);});
