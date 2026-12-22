import { createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { byDrainage, meetsCatchments, type DrainageIndex, type DrainageMatch, type Release, type SiteGeometry,
  type SiteQuery, type SiteRecordJson } from "../sites/types";
import type { WaterAsset } from "./types";
import { utilitySitePins, verifiedUtilities } from "./utilities";
import { readWaterLayers, siteWater, waterMetric } from "./water";

type Entry={id:number;record:SiteRecordJson;lot:SiteGeometry};
type Layers=Awaited<ReturnType<typeof readWaterLayers>>;
type Summary={catchments:DrainageMatch["catchments"];nearby:WaterAsset[];partial:boolean};
type Inventory=NonNullable<Awaited<ReturnType<typeof verifiedUtilities>>>;

function catalogue(release:Release,inventory:Inventory,layers:Layers):DrainageIndex {
  const sources=layers.map(({source:{layer,label,available,sourceDate,url,sha256}})=>
    ({layer,label,available,sourceDate,url,sha256}));
  const {provider,retrieved,credit,reuse,limitations}=layers[0].source;
  const catchments=layers[0].features.map(({properties:p})=>({
    code:p.SUB_CATCHMENT_NBR,name:p.SUB_CATCHMENT_NAME,sourceId:String(p.source_id),
  })).sort((a,b)=>a.name.localeCompare(b.name));
  const radiusM=layers[1].source.radiusM;
  const version=createHash("sha256").update(JSON.stringify([release.version,inventory.digest,radiusM,sources,waterMetric]))
    .digest("hex").slice(0,24);
  return {version,provider,retrieved,credit,reuse,radiusM,sources,catchments,
    note:"Shares use the site register scale. Distances use the nearest point on the entire site, measured locally on GRS80. Zero includes edge contacts. "+limitations};
}

// Compute summaries on the first filtered request only. The individual map
// and district search use the same full outlines, holes, scale and distances.
async function build(release:Release,entries:Entry[],inventory:Inventory,layers:Layers,signal:AbortSignal) {
  const db=new DatabaseSync(inventory.file,{readOnly:true});
  try {
    const pins=utilitySitePins(db,release.register);
    if (pins.size!==entries.length || entries.some(e=>!pins.has(e.id))) throw Error("Unmatched drainage outlines");
  } finally { db.close(); }
  const rows=new Map<number,Summary>();
  for (const {id,record,lot} of entries) {
    signal.throwIfAborted();
    const site={...record,lot,layers:[]};
    const water=await siteWater({site,release,uuid:record.addresses[0].uuid},true,false,layers);
    if (!water.available) throw Error("Incomplete drainage map");
    rows.set(id,{catchments:water.catchments.map(({code,percent})=>({code,percent})),
      nearby:water.nearby,partial:water.partial});
  }
  return rows;
}

let cached:{version:string;rows:Map<number,Summary>}|undefined;

// Verify the opt-in, source hashes and layer availability on every page.
// A failed source cannot turn a nearby search into a false empty result.
export async function searchDrainage(release:Release,entries:Entry[],q:SiteQuery,signal:AbortSignal,directory?:string) {
  const active=byDrainage(q);
  if (!active && q.overview!=="map") return;
  try {
    const inventory=await verifiedUtilities();
    const layers=inventory && await readWaterLayers(directory);
    if (inventory && layers?.[0].source.available) {
      const info=catalogue(release,inventory,layers);
      if (!active) return {info};
      if (q.drainageVersion!=null && q.drainageVersion!==info.version) {
        throw new EvidenceError(422,"The local drainage map changed. Reload the district and restart this selection.");
      }
      if (q.catchmentCode && !info.catchments.some(c=>c.code===q.catchmentCode)) {
        throw new EvidenceError(422,"Choose a code from drainageIndex.catchments in the local map.");
      }
      const selected=info.sources.slice(1).filter(s=>q.waterLayer==="any" || s.layer===q.waterLayer);
      if (q.waterLayer && (!selected.length || selected.some(s=>!s.available))) {
        throw new EvidenceError(422,"The chosen water layer is unavailable. Choose an installed layer or clear the water filter.");
      }
      if (cached?.version!==info.version) {
        cached={version:info.version,rows:await build(release,entries,inventory,layers,signal)};
      }
      const rows=new Map<number,DrainageMatch>();
      const radius=q.maxWaterDistanceM??info.radiusM;
      for (const [id,{catchments,nearby,partial}] of cached.rows) {
        if (!meetsCatchments(catchments,q)) continue;
        if (!q.waterLayer) {
          rows.set(id,{catchments});
          continue;
        }
        if (partial) throw new EvidenceError(422,"The local map does not cover every search window. Clear the water filter.");
        const matches=nearby.filter(a=>a.distanceM<=radius && (q.waterLayer==="any" || a.layer===q.waterLayer));
        if (!matches.length) continue;
        const {layer,sourceId,distanceM}=matches[0];
        rows.set(id,{catchments,nearby:{count:matches.length,layer,sourceId,distanceM}});
      }
      return {info,rows};
    }
  } catch (error) {
    signal.throwIfAborted();
    if (error instanceof EvidenceError) throw error;
    if (active) console.error("Cannot read local drainage",error);
  }
  if (active) throw new EvidenceError(422,"Local drainage is unavailable. Clear the drainage filters to see other sites.");
}
