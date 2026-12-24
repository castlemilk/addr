import { readFileSync, statSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { dataFolder,publicMode } from "../public/mode";
import { isVersion, type Release, type Suburb } from "./types";

export type Manifest = Omit<Release,"version"> & {
  schema:number; audience?:"public"; issues:Record<string,number>; installed:Record<string,number>; transactions:number;
  official:Record<string,number>; excluded:Record<string,number>; marketLocalities:number;
};
export type Snapshot = {db:DatabaseSync; release:Release; manifest:Manifest};
export function directory() {
  // Releases are mounted at runtime and must stay outside the Next bundle.
  return path.resolve(/*turbopackIgnore: true*/ process.env.ADDR_SUBURBS_DIR || dataFolder("suburbs"));
}

let cache:(Snapshot & {key:string})|undefined;

// The pointer is replaced atomically. Readers pin the immutable file for one
// synchronous query. No network calls or awaits while holding the connection.
export function snapshot(version?:string):Snapshot {
  const base=directory();
  try {
    const file=path.join(base,"current.json");
    const {active}=JSON.parse(readFileSync(file,"utf8"));
    if (typeof active!=="string" || !isVersion(active)) throw Error("Invalid release");
    if (version!=null && version!==active) throw new EvidenceError(422,"The suburb release changed. Reload to start a new selection.");
    const database=path.join(base,"releases",active+".sqlite");
    const stat=statSync(database);
    const key=[database,stat.ino,stat.size,stat.ctimeMs].join("/");
    if (cache?.key===key) return cache;
    const db=new DatabaseSync(database,{readOnly:true});
    try {
      db.exec("PRAGMA query_only=ON; PRAGMA busy_timeout=500");
      if (db.prepare("PRAGMA user_version").get()?.user_version!==1) throw Error("Unsupported snapshot");
      const manifest:Manifest=JSON.parse(String(db.prepare("SELECT document FROM manifest").get()?.document));
      const {schema,createdAt,geographicLocalities,sourceEntries,linkedPairs,addresses,marketRows,coverage,states,sources}=manifest;
      // The full release also holds addresses, listings and records whose terms aren't settled.
      if (publicMode() && manifest.audience!=="public") throw Error("Not a public release");
      if (schema!==1 || !geographicLocalities || !sources?.length) throw Error("Incomplete snapshot");
      const release={version:active,createdAt,geographicLocalities,sourceEntries,linkedPairs,addresses,marketRows,coverage,states,sources};
      cache?.db.close();
      cache={db,release,manifest,key};
      return cache;
    } catch (error) { db.close(); throw error; }
  } catch (error) {
    if (error instanceof EvidenceError) throw error;
    throw new EvidenceError(503,"The national suburb snapshot is unavailable.");
  }
}

export function summary(row?:{summary?:unknown}):Suburb {
  if (!row?.summary) throw new EvidenceError(404,"This locality is not in the installed geography.");
  return JSON.parse(String(row.summary));
}
export function suburbBySlug(state:string,slug:string) {
  return summary(snapshot().db.prepare("SELECT summary FROM locality WHERE state=? AND slug=?").get(state.toUpperCase(),slug));
}
export function suburbByCode(db:DatabaseSync,sal:string) {
  return summary(db.prepare("SELECT summary FROM locality WHERE sal=?").get(sal));
}
export function suburbForAddress(uuid:string) {
  const row=snapshot().db.prepare("SELECT summary FROM locality JOIN address USING(sal) WHERE uuid=? OR peer=?").get(uuid,uuid);
  return row ? summary(row) : null;
}

export function bad(reason:string):never { throw new EvidenceError(400,reason); }
export function words(input:string) {
  return input.normalize("NFKD").replace(/[^\x00-\x7F]/g,"").toLowerCase().replace(/'/g,"").replace(/[^a-z0-9]+/g," ").trim();
}

export class Selection {
  parts:string[]=[];
  params:(string|number)[]=[];
  add(sql:string,...values:(string|number)[]) {
    this.parts.push(sql);
    this.params.push(...values);
  }
  get where() {return this.parts.length ? " WHERE "+this.parts.join(" AND ") : "";}
  bounds(box:string|undefined,layer:"geo_index"|"pin_index") {
    if (box==null) return;
    const coords=box.split(",");
    const [west,south,east,north]=coords.map(Number);
    if (coords.length!==4 || !coords.every(n=>/^-?\d+(\.\d+)?$/.test(n.trim())) ||
        !(west>=-180 && west<east && east<=180 && south>=-90 && south<north && north<=90)) {
      bad("Choose west,south,east,north in WGS84 degrees.");
    }
    this.add("rowid IN (SELECT id FROM "+layer+" WHERE east>=? AND west<=? AND north>=? AND south<=?)",west,east,south,north);
    // RTree boxes round outwards to float32. Retest pins at source precision.
    if (layer==="pin_index") this.add("lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?",west,east,south,north);
  }
}

export function page(q:{limit?:number;offset?:number},total:number,defaultLimit:number) {
  const {limit=defaultLimit,offset=0}=q;
  if (!(Number.isInteger(limit) && limit>=1 && limit<=200 && Number.isInteger(offset) && offset>=0 && offset<=1000000)) bad("Invalid page.");
  return {limit,offset,total,nextOffset:offset+limit<total ? offset+limit : null};
}
