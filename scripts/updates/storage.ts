import { closeSync, mkdirSync, openSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { publicArchive, updatesFile } from "../../src/lib/updates/database";
import { transaction } from "../../src/lib/community/storage";
import { words } from "../../src/lib/suburbs/database";
import { publicMode } from "../../src/lib/public/mode";
import type { Update } from "../../src/lib/updates/model";
import { councilDirectory, newswire } from "./councils";
import { australian, eventDay, normalize, type Row, type Source } from "./normalize";

const schema=`
  CREATE TABLE sources(
    id TEXT PRIMARY KEY, name TEXT NOT NULL, url TEXT NOT NULL, credit TEXT, targets TEXT NOT NULL,
    config TEXT, etag TEXT, modified TEXT, attempted INTEGER, success INTEGER, failure TEXT,
    skipped INTEGER NOT NULL DEFAULT 0, manual INTEGER NOT NULL DEFAULT 0
  );
  CREATE TABLE items(
    id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES sources(id), url TEXT NOT NULL,
    category TEXT NOT NULL, search TEXT NOT NULL, day TEXT NOT NULL,
    first_seen INTEGER NOT NULL, changed INTEGER NOT NULL, revision INTEGER NOT NULL, document TEXT NOT NULL
  );
  CREATE INDEX source_items ON items(source);
  CREATE INDEX item_date ON items(day DESC,changed DESC,id);
  CREATE INDEX item_link ON items(url,changed DESC,id);
  CREATE TABLE history(
    item TEXT NOT NULL REFERENCES items(id), revision INTEGER NOT NULL, changed INTEGER NOT NULL,
    document TEXT NOT NULL, PRIMARY KEY(item,revision)
  ) WITHOUT ROWID;
  CREATE TABLE locations(
    item TEXT NOT NULL REFERENCES items(id), target TEXT NOT NULL, level TEXT NOT NULL, area TEXT NOT NULL,
    PRIMARY KEY(item,target,area)
  ) WITHOUT ROWID;
  CREATE INDEX coverage ON locations(area,level,target,item);
  CREATE INDEX direct ON locations(target,level,item);
  PRAGMA user_version=1;
`;

export function writer() {
  const file=updatesFile();
  mkdirSync(dirname(file),{recursive:true,mode:0o700});
  closeSync(openSync(file,"a",0o600));
  const db=new DatabaseSync(file);
  try {
    db.exec("PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL");
    transaction(db,()=>{
      const version=db.prepare("PRAGMA user_version").get()?.user_version;
      if (version===0) db.exec(schema+(publicMode() ? "PRAGMA application_id="+publicArchive+";" : ""));
      else if (version!==1) throw new Error("Unsupported updates database");
      // Either kind of refresh would mix sources the other keeps out.
      if (publicMode()!==(db.prepare("PRAGMA application_id").get()?.application_id===publicArchive)) {
        throw new Error("The public site and the full copy each need an updates folder of their own");
      }
    });
    return db;
  } catch (error) { db.close();throw error; }
}

/** Drops what earlier rules let in. The archive should never hold more than its sources and `held` allow today. */
export function prune(db:DatabaseSync,allowed:(id:string)=>boolean,held:(update:Update)=>boolean=()=>false) {
  const document=(row:Record<string,unknown>):Update=>JSON.parse(String(row.document));
  const items=[...db.prepare("SELECT id,document FROM items").all().filter(row=>held(document(row))).map(row=>row.id),
    // An earlier wording can say more than the current one.
    ...db.prepare("SELECT item,document FROM history").all().filter(row=>held(document(row))).map(row=>row.item)] as string[];
  const gone=db.prepare("SELECT id FROM sources").all().map(row=>String(row.id)).filter(id=>!allowed(id));
  transaction(db,()=>{
    for (const id of new Set(items)) {
      for (const table of ["locations","history"]) db.prepare("DELETE FROM "+table+" WHERE item=?").run(id);
      db.prepare("DELETE FROM items WHERE id=?").run(id);
    }
    for (const id of gone) {
      for (const table of ["locations","history"]) db.prepare("DELETE FROM "+table+" WHERE item IN (SELECT id FROM items WHERE source=?)").run(id);
      db.prepare("DELETE FROM items WHERE source=?").run(id);
      db.prepare("DELETE FROM sources WHERE id=?").run(id);
    }
  });
  return gone;
}

export function previous(db:DatabaseSync,source:Source) {
  const result=db.prepare("SELECT * FROM sources WHERE id=?").get(source.id);
  const reusable=result?.config===source.config && result?.success;
  return {last:result?.attempted,success:reusable ? Number(result.success) : 0,
    etag:reusable && result.etag ? String(result.etag) : "",
    modified:reusable && result.modified ? String(result.modified) : ""};
}

type Batch={rows:Row[];skipped:number;etag?:string;modified?:string} | {unchanged:true} | {failure:string};

// The network and all parsing finish before taking the write lock. If another
// process refreshed this source in the meantime, never roll back its newer data.
export function store(db:DatabaseSync,source:Source,prior:ReturnType<typeof previous>,batch:Batch,now=Date.now()) {
  return transaction(db,()=>{
    if (previous(db,source).last!==prior.last) throw new Error("Concurrent refresh for "+source.id+"; retry.");
    const time=Math.max(now,Number(prior.last??0)+1);
    db.prepare(`INSERT INTO sources(id,name,url,credit,targets,attempted,manual) VALUES(?,?,?,?,?,?,?)
      ON CONFLICT(id) DO UPDATE SET attempted=excluded.attempted`)
      .run(source.id,source.name,source.url,source.credit??null,JSON.stringify(source.targets),time,Number(source.manual));
    if ("failure" in batch) {
      db.prepare("UPDATE sources SET failure=? WHERE id=?").run(batch.failure,source.id);
      return;
    }
    if ("unchanged" in batch) {
      if (!prior.success) throw new Error("No prior feed for 304");
      db.prepare("UPDATE sources SET success=?,failure=NULL WHERE id=?").run(time,source.id);
      return {added:0,revised:0};
    }
    db.prepare(`UPDATE sources SET name=?,url=?,credit=?,targets=?,config=?,etag=?,modified=?,
      success=?,skipped=?,manual=?,failure=NULL WHERE id=?`)
      .run(source.name,source.url,source.credit??null,JSON.stringify(source.targets),source.config,batch.etag??null,
        batch.modified??null,time,batch.skipped,Number(source.manual),source.id);
    return writeRows(db,source,batch.rows,time);
  });
}

// Called inside the source transaction for both new feeds and local corrections.
function writeRows(db:DatabaseSync,source:Source,rows:Row[],time:number) {
  const find=db.prepare("SELECT document,revision FROM items WHERE id=?");
  const save=db.prepare(`INSERT INTO items(id,source,url,category,search,day,first_seen,changed,revision,document)
      VALUES (?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(id) DO UPDATE SET url=excluded.url, category=excluded.category, search=excluded.search,
        day=excluded.day, changed=excluded.changed, revision=excluded.revision, document=excluded.document`);
  const archive=db.prepare("INSERT INTO history SELECT id,revision,changed,document FROM items WHERE id=?");
  const clear=db.prepare("DELETE FROM locations WHERE item=?");
  const index=db.prepare("INSERT INTO locations(item,target,level,area) VALUES(?,?,?,?)");
  let added=0,revised=0;
  for (const {id,update,targets} of rows) {
    const old=find.get(id);
    const document=JSON.stringify(update);
    if (old?.document===document) continue;
    if (old) {
      const earlier=JSON.parse(String(old.document));
      if (earlier.updatedOn && !source.manual && (eventDay(update)??"")<earlier.updatedOn) continue;
      archive.run(id);
      clear.run(id);
      revised++;
    } else added++;
    const search=words([update.title,update.summary,update.publisher,update.reference,source.name,...update.scopes.map(p=>p.label)].join(" "));
    const day=eventDay(update)??australian.format(time);
    save.run(id,source.id,update.url,update.category,search,day,time,time,Number(old?.revision??0)+1,document);
    for (const {scope,ancestors} of targets) {
      for (const area of ancestors) index.run(id,scope.key,scope.level,area);
    }
  }
  return {added,revised};
}

// A notice can leave a rolling feed before the council matcher improves.
// Correct only dated, council-wide notices from the same source configuration.
// Never advance fetch timestamps or clear failures when working offline.
export function rematchCouncils(db:DatabaseSync,sources:Source[]) {
  const directory=councilDirectory();
  const archived=db.prepare("SELECT id,document FROM items WHERE source=?");
  let corrected=0;
  for (const source of sources) {
    if (source.manual || source.url!==newswire || source.category!=="council" || source.targets.length!==1) continue;
    const state=source.targets[0].ancestors[1];
    if (!state) continue;
    corrected+=transaction(db,()=>{
      const prior=previous(db,source);
      if (!prior.success) return 0;
      const revisions:Row[]=[];
      for (const record of archived.iterate(source.id)) {
        const {scopes,...item}=JSON.parse(String(record.document)) as Update;
        if (scopes.length!==1 || scopes[0].level!=="council" || item.match || !item.publishedOn) continue;
        const key=scopes[0].key;
        const suburb=directory.mention(key,item.title);
        if (!suburb || directory.lookup(state,item)!==key) continue;
        const row=normalize(source,{...item,places:[suburb],match:"headline"});
        // The publisher's original GUID may differ from the public URL.
        revisions.push({...row,id:String(record.id)});
      }
      return revisions.length ? writeRows(db,source,revisions,Math.max(Date.now(),prior.success+1)).revised : 0;
    });
  }
  return corrected;
}
