import { createHash } from "node:crypto";
import { closeSync,createReadStream,existsSync,openSync,readdirSync,readSync,realpathSync,statSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

// The Melbourne Water flood study may not leave the computer that holds it. The public site has no page that reads it,
// and this keeps the files themselves off the server: with any of them there, the site won't start.

/** The files of the study as it was received. scripts/ml/flood_study.py pins the same three. */
const received=new Set([
  "2785daf9b75f7fb625d24fbefbfcc9c4d815d98f289117defb29cfd8273a133e",
  "bac8419d00598c5534969578224a22ce901ef6d9a0b7315115d5b262bedced22",
  "6baf9b36d4786fee9faa313e6d57e34dc2de6b031d523ad8c8e0ecc04cbf60dc",
]);
/** cmd/server/public.go refuses the same settings. */
export const privateSettings=["ADDR_LOCAL_FLOOD_STUDY","ADDR_LOCAL_UTILITIES","ADDR_EXPLORER_STUDY"];

const sqlite=(file:string)=>{
  const head=Buffer.alloc(16),handle=openSync(file,"r");
  try { return readSync(handle,head,0,16,0)===16 && head.toString("latin1")==="SQLite format 3\0"; }
  finally { closeSync(handle); }
};
async function digest(file:string) {
  const hash=createHash("sha256");
  for await (const part of createReadStream(file)) hash.update(part);
  return hash.digest("hex");
}

/** An index built with the study says so in its release record, whatever the file is called. */
function holdsStudy(file:string) {
  const db=new DatabaseSync(file,{readOnly:true});
  try {
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").get()) return false;
    const columns=db.prepare("PRAGMA table_info(metadata)").all().map(column=>column.name);
    if (!columns.includes("key") || !columns.includes("value")) return false;
    const release=db.prepare("SELECT value FROM metadata WHERE key='release'").get()?.value;
    return release!=null && !!JSON.parse(String(release))?.study;
  } finally { db.close(); }
}

async function why(file:string,beside:Set<string>) {
  const name=path.basename(file).toLowerCase();
  if (name.startsWith("analysis-local.sqlite")) return "the site index built with the flood study";
  if (["ids.json","attrs.json","extents.geojson"].includes(name) && beside.has("attrs.json") && beside.has("extents.geojson")) return "a copy of the flood study";
  try {
    if (sqlite(file)) return holdsStudy(file) ? "a database built with the flood study" : undefined;
    if (/\.(?:geo)?json$/.test(name) && received.has(await digest(file))) return "a copy of the flood study";
  } catch { return "a file that can’t be read, so there’s no telling what it holds"; }
}

/** Everything that should stop a public server from starting. An empty list means it may. */
export async function launchProblems(folders:string[],env:Record<string,string|undefined>=process.env) {
  const problems=privateSettings.filter(name=>env[name] && env[name]!=="0").map(name=>name+" is set, and it opens private data");
  const seen=new Set<string>(),queue=folders.filter(folder=>existsSync(folder));
  for (let at;(at=queue.pop());) {
    const folder=realpathSync(at);
    if (seen.has(folder)) continue;
    seen.add(folder);
    const entries=readdirSync(folder).filter(name=>name!=="node_modules" && name!==".git");
    const beside=new Set(entries.map(name=>name.toLowerCase()));
    for (const name of entries) {
      const file=path.join(folder,name),stat=statSync(file,{throwIfNoEntry:false});
      if (stat?.isDirectory()) queue.push(file);
      else if (stat?.isFile()) {
        const reason=await why(file,beside);
        if (reason) problems.push(file+" is "+reason);
      }
    }
  }
  return problems;
}

/** The folders the running site can read. */
export const dataFolders=()=>["data",process.env.ADDR_SUBURBS_DIR,process.env.ADDR_UPDATES_DIR]
  .flatMap(folder=>folder ? [path.resolve(/*turbopackIgnore: true*/ folder)] : []);
