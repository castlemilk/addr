import { createHash } from "node:crypto";
import { statSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { Release, SiteGeometry, SiteRecordJson, SiteResults } from "./types";

type District = NonNullable<SiteResults["planning"]>;
type Match = NonNullable<SiteRecordJson["planningMatch"]>;
type Manifest = Omit<District,"options"> & Pick<Release,"register"|"planning"|"streets"> & {coverageDigest:string};
type Hit = {match:Match;clip:SiteGeometry|null};
type Index = {info:District; codes:Map<string,Map<string,Hit>>};
type Coverage = Record<string,{name:string;layer:string;matches:[string,number,number,SiteGeometry|null,string[]?][]}>;

export const planningFile = path.resolve("data/property-register/constraints.sqlite");
export const planningDigest = (raw:string) => createHash("sha256").update(raw).digest("hex");

export function planningManifest(db:DatabaseSync,release:Release) {
  const meta = db.prepare("SELECT value FROM metadata WHERE key=?");
  const raw = String(meta.get("release")?.value);
  if (planningDigest(raw)!==JSON.parse(String(meta.get("releaseDigest")?.value))) throw Error("Planning manifest changed");
  const manifest:Manifest = JSON.parse(raw);
  const {register,planning,streets} = manifest;
  if (register===release.register && planning===release.planning && streets===release.streets) return manifest;
}

let cache:{key:string;index:Index}|undefined;

// Query and design use the same immutable, atomically replaced planning snapshot.
// Only partial intersections need extra geometry. Whole matches reuse the site.
export function planningIndex(release:Release,file=planningFile):Index|undefined {
  try {
    const stat = statSync(file,{throwIfNoEntry:false});
    if (!stat) return;
    const key = JSON.stringify([file,stat.dev,stat.ino,stat.size,stat.ctimeMs,release.register,release.planning,release.streets]);
    if (cache?.key===key) return cache.index;
    const db = new DatabaseSync(file,{readOnly:true});
    try {
      const manifest = planningManifest(db,release);
      if (!manifest) return;
      const {version,mappedSites,coverageDigest,sources,credit} = manifest;
      const raw = String(db.prepare("SELECT value FROM metadata WHERE key='coverage'").get()?.value);
      if (planningDigest(raw)!==coverageDigest) throw Error("Planning coverage changed");
      const coverage:Coverage = JSON.parse(raw);
      const codes:Index["codes"] = new Map();
      const options = Object.keys(coverage).sort().map(code=>{
        const {name,layer,matches} = coverage[code];
        const sites = new Map<string,Hit>();
        let smallSites = 0;
        for (const [key,areaM2,percent,clip,repairedSourceIds=[]] of matches) {
          if (sites.has(key) || !(areaM2>0 && percent>0 && percent<=100)) throw Error("Invalid mapped intersection");
          if (!clip && !(clip===null && percent===100)) throw Error("Missing partial control clip");
          const small = percent<1;
          if (small) smallSites++;
          sites.set(key,{match:{code,areaM2,percent,small,repairedSourceIds},clip});
        }
        codes.set(code,sites);
        return {code,name,layer,sites:sites.size,smallSites};
      });
      const index = {info:{version,mappedSites,options,sources,credit},codes};
      cache = {key,index};
      return index;
    } finally { db.close(); }
  } catch (error) {
    console.error("Cannot verify district planning coverage",error);
  }
}
