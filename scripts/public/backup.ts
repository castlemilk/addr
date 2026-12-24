import { mkdirSync,readdirSync,renameSync,rmSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { updatesFile } from "../../src/lib/updates/database";

// A dated copy of the news archive, taken while the site runs. The suburb data isn't copied: it comes from a file
// that addr's own computer keeps. Usage: node bin/backup.cjs <folder> [how many to keep]
const [folder,keep="14"]=process.argv.slice(2),kept=Number(keep);
if (!folder || !Number.isInteger(kept) || kept<1) throw Error("Usage: node bin/backup.cjs <folder> [how many to keep]");
mkdirSync(folder,{recursive:true,mode:0o700});
const file=path.join(folder,"updates-"+new Date().toISOString().slice(0,10)+".sqlite"),draft=file+".part";
rmSync(draft,{force:true});
const db=new DatabaseSync(updatesFile(),{readOnly:true});
try { db.prepare("VACUUM INTO ?").run(draft); } finally { db.close(); }
const copy=new DatabaseSync(draft,{readOnly:true});
try { if (copy.prepare("PRAGMA integrity_check").get()?.integrity_check!=="ok") throw Error("The copy is damaged"); } finally { copy.close(); }
renameSync(draft,file);
const old=readdirSync(folder).filter(name=>/^updates-\d{4}-\d\d-\d\d\.sqlite$/.test(name)).sort().slice(0,-kept);
for (const name of old) rmSync(path.join(folder,name));
console.log("Copied the news archive to "+file+(old.length ? ", and removed "+old.length+" older" : ""));
