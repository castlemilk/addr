import { readFileSync, statSync } from "node:fs";
import { parseArgs } from "node:util";
import { setTimeout as delay } from "node:timers/promises";
import { withReader } from "../../src/lib/updates/database";
import { builtins, configured, manual } from "./sources";
import { prune, rematchCouncils, writer } from "./storage";
import { refresh } from "./refresh";
import { held } from "../public/people";
import { publicSource } from "../public/sources";
import { check } from "./normalize";
import { publicMode } from "../../src/lib/public/mode";

const usage=`task updates -- refresh [--source ID] [--due] [--sources feeds.json]
task updates -- import items.json
task updates -- rematch-councils
task updates -- prune
task updates -- status`;
function read(file:string) {
  const info=statSync(file);
  check(info.isFile() && info.size<=4*1024*1024,"Expected a local JSON file up to 4 MiB");
  return JSON.parse(readFileSync(file,"utf8"));
}
function status() {
  withReader(db=>{
    if (!db) return console.log("No updates stored. Run task updates -- refresh");
    const sources=db.prepare(`SELECT s.id, count(i.id) AS items,s.skipped,datetime(s.success/1000,'unixepoch') AS success_utc,
      s.failure FROM sources s LEFT JOIN items i ON i.source=s.id GROUP BY s.id ORDER BY s.id`).all();
    console.table(sources);
    console.log(db.prepare("SELECT count(DISTINCT url) AS links, sum(revision-1) AS revisions FROM items").get());
  });
}
// Space actual HTTP requests to the same publisher, including project
// details. Deferred feeds and local imports have no delay.
const last=new Map<string,number>();
const fetchSource:typeof fetch=async (input,options)=>{
  const {hostname}=new URL(input instanceof Request?input.url:input);
  const gap=hostname==="councilnewswire.au"?650:hostname==="www.cmtedd.act.gov.au"?3000:
    (hostname==="statements.qld.gov.au" || hostname.endsWith(".vic.gov.au"))?1000:0;
  const wait=(last.get(hostname)??0)+gap-Date.now();
  if (wait>0) await delay(wait);
  last.set(hostname,Date.now());
  return fetch(input,options);
};

async function main() {
  const {positionals,values}=parseArgs({allowPositionals:true,options:{
    source:{type:"string"},sources:{type:"string"},due:{type:"boolean"},help:{type:"boolean"},
  }});
  const [operation,file]=positionals;
  if (values.help || !operation) return console.log(usage);
  if (operation==="status") return status();
  if (operation==="prune") {
    check(publicMode() && positionals.length===1 && !values.source && !values.sources && !values.due,"Only the public site's archive is pruned: task public:news -- prune");
    const db=writer();
    try { for (const id of prune(db,publicSource,held)) console.log(id,"removed"); }
    finally { db.close(); }
    return;
  }
  check(!publicMode() || (operation==="refresh" && !values.sources),"The public site only takes the sources in scripts/public/sources.ts");
  if (operation==="rematch-councils") {
    check(positionals.length===1 && !values.source && !values.sources && !values.due,usage);
    const sources=builtins().map(channel=>channel.source);
    const db=writer();
    try { console.log({revised:rematchCouncils(db,sources)}); }
    finally { db.close(); }
    return;
  }
  check((operation==="refresh" && !file) || (operation==="import" && file && positionals.length===2 &&
    !values.source && !values.sources && !values.due),usage);
  const all=operation==="import" ? [manual(read(file))] : values.sources ? configured(read(values.sources)) : builtins();
  check(new Set(all.map(c=>c.source.id)).size===all.length,"Duplicate source key");
  const channels=all.filter(c=>!values.source || c.source.id===values.source);
  check(channels.length>0,"Unknown source");
  const db=writer();
  try {
    if (publicMode()) for (const id of prune(db,publicSource,held)) console.log(id,"removed");
    for (const channel of channels) {
      try {
        const result=await refresh(db,channel,values.due,fetchSource);
        console.log(channel.source.id,result);
      } catch (error) {
        console.error(channel.source.id,error instanceof Error ? error.message : "Refresh failed");
        process.exitCode=1;
      }
    }
  } finally { db.close(); }
}
main().catch(error=>{
  console.error(error instanceof Error ? error.message : "Cannot run import");
  process.exitCode=1;
});
