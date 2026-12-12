import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { surfaceValues } from "../surface-values";
import type { Planning } from "./types";

const filename=path.join(process.cwd(),"data/property-register/planning.sqlite");
const layers=["plan_overlay","plan_zone"] as const;

/** A zero intersection is meaningful only with both layers and the exact outline.
 * Hold a single generation for the entire comparison, including during a rebuild. */
function read<T>(run:(lookup:(key:string)=>Planning|null)=>T):T|null {
  let db:DatabaseSync|undefined;
  try {
    db=new DatabaseSync(filename,{readOnly:true});
    if (db.prepare("PRAGMA user_version").get()?.user_version!==1) return null;
    const {version,sources,credit,urls}=Object.fromEntries(db.prepare("SELECT key,value FROM metadata")
      .all().map(({key,value})=>[String(key),JSON.parse(String(value))]));
    if (!/^[a-f0-9]{16}$/.test(version)) return null;
    const regions=new Map<string,Planning["sources"]>();
    for (const region of Object.keys(sources)) {
      const source=sources[region];
      if (!layers.every(k=>source[k]?.matched>0 && /^[a-f0-9]{64}$/.test(source[k].sha256) &&
          Number.isFinite(Date.parse(source[k].retrieved)) && urls[k]?.startsWith("https://"))) continue;
      regions.set(region,layers.map(layer=>({
        layer,url:urls[layer],retrieved:source[layer].retrieved,sha256:source[layer].sha256,
      })));
    }
    const query=db.prepare("SELECT result,region FROM lot WHERE key=?");
    return run(key=>{
      const row=query.get(key);
      const coverage=regions.get(String(row?.region));
      if (!row || !coverage) return null;
      const {areaM2,percent,controls}=JSON.parse(String(row.result)) as Planning;
      if (!(Number.isFinite(areaM2) && areaM2>=0) || !Number.isFinite(percent) ||
          percent<0 || percent>100 || !Array.isArray(controls) || (controls.length===0)!==(areaM2===0) ||
          !controls.every(c=>c.geometry.type==="Polygon" && c.areaM2>0 && layers.includes(c.layer))) return null;
      return {version,credit,areaM2,percent,controls,sources:coverage};
    });
  } catch {
    return null;
  } finally { db?.close(); }
}

export function planningFor(surfaceKey?:string) {
  return surfaceKey ? read(lookup=>lookup(surfaceKey)) : null;
}

export function planningValues(index:DatabaseSync,region:string) {
  return read(lookup=>surfaceValues(index,region,key=>lookup(key)?.percent));
}
