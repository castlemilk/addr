import { createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import type { Release, SiteGeometry, SiteRecordJson, SiteResults } from "../sites/types";
import { siteFrame } from "./geometry";
import { levelColumns, screenLevels } from "./service-levels";
import type { RecordLine } from "./types";
import { nearbyRecord, nearest, readPaths, searchBounds, utilitySitePins, verifiedUtilities } from "./utilities";

type Entry={id:number;record:SiteRecordJson;lot:SiteGeometry};
type Match=SiteResults["sewerMatches"][string];
type Inventory=NonNullable<Awaited<ReturnType<typeof verifiedUtilities>>>;
type Index={key:string;info:NonNullable<SiteResults["sewerArchive"]>;flags:Map<number,Match>;incomplete:Map<number,Match>};

function summarise(records:RecordLine[]):Match {
  const inside=records.filter(r=>r.relation==="inside");
  const boundary=records.filter(r=>r.relation==="boundary");
  const [first]=(inside.length ? inside : boundary.length ? boundary : records).sort(nearest);
  return {inside:inside.length,boundary:boundary.length,nearby:records.length-inside.length-boundary.length,
    firstLayer:first.layer,firstSourceId:first.sourceId};
}

// Check each complete source geometry once. Join the remaining candidates to
// the district with exactly the same window, radii and clipping as Site design.
function build(db:DatabaseSync,inventory:Inventory,release:Release,entries:Entry[],signal:AbortSignal,key:string):Index {
  const {digest:sha256,retrieved}=inventory;
  const pins=utilitySitePins(db,release.register);
  const sources=inventory.layers.filter(([,group])=>group==="sewer").map(([layer,group,label,provider,radiusM])=>{
    signal.throwIfAborted();
    const note=db.prepare("SELECT source_url FROM source_notes WHERE layer=? AND query_day=?").get(layer,retrieved);
    if (!note?.source_url) throw Error("Missing sewer layer source");
    const fields=levelColumns(layer).join(",");
    const items=db.prepare(`SELECT gpkg_rowid,source_id,geom,${fields} FROM ${layer} ORDER BY gpkg_rowid`).all().map(row=>{
      if (!(row.geom instanceof Uint8Array)) throw Error("Missing sewer geometry");
      return {layer,row,paths:readPaths(row.geom)};
    });
    const screened=screenLevels(db,items,release,readPaths);
    if (!screened || screened.method.elevationVersion!==release.elevation) throw Error("Incomplete sewer check inputs");
    const candidates=new Map<number,{sourceId:string;paths:typeof items[number]["paths"];review:boolean}>();
    screened.checks.forEach(({review,terrainStatus},i)=>{
      if (!review && terrainStatus==="within_limit") return;
      const {row,paths}=items[i];
      candidates.set(Number(row.gpkg_rowid),{sourceId:String(row.source_id),paths,review});
    });
    const query=db.prepare(`SELECT id FROM rtree_${layer}_geom WHERE maxx>=? AND minx<=? AND maxy>=? AND miny<=?`);
    return {layer,group,label,provider,radiusM,sourceUrl:String(note.source_url),query,candidates};
  });
  const flags=new Map<number,Match>(),incomplete=new Map<number,Match>();
  for (const {id,record,lot} of entries) {
    signal.throwIfAborted();
    if (!pins.has(id)) throw Error("Utility register and site outline disagree");
    const frame=siteFrame({release,site:{...record,lot,layers:[]}});
    const window=searchBounds(frame);
    const {west,east,south,north}=window;
    const flagged:RecordLine[]=[],unknown:RecordLine[]=[];
    for (const source of sources) {
      for (const {id:rowId} of source.query.iterate(west,east,south,north)) {
        const candidate=source.candidates.get(Number(rowId));
        if (!candidate) continue;
        const {paths,sourceId,review}=candidate;
        const hit=nearbyRecord(source,paths,frame,window,{sourceId,attributes:[],inset:null,flag:""});
        if (hit) (review ? flagged : unknown).push(hit);
      }
    }
    if (flagged.length) flags.set(id,summarise(flagged));
    if (unknown.length) incomplete.set(id,summarise(unknown));
  }
  const version=createHash("sha256").update(JSON.stringify([key,[...flags],[...incomplete]])).digest("hex").slice(0,24);
  const {provider,sourceUrl}=sources[0];
  const note="Local review only. A record can be near several sites. Units and vertical datum are unverified. "+
    "These checks cannot establish depths, connections or clearance. Yarra Valley Water requires prior written consent for materials for sale.";
  return {key,info:{version,provider,sourceUrl,sha256,retrieved,note},flags,incomplete};
}

// The district release pins the register and terrain. Verify the opt-in
// and GeoPackage digest before every read, including pagination.
let cached:Index|undefined;
export async function searchSewer(release:Release,entries:Entry[],filter:string|undefined,signal:AbortSignal) {
  try {
    const inventory=await verifiedUtilities();
    if (inventory) {
      if (!filter) return {available:true};
      const key=release.version+"/"+inventory.digest;
      if (cached?.key!==key) {
        const db=new DatabaseSync(inventory.file,{readOnly:true});
        try { cached=build(db,inventory,release,entries,signal,key); }
        finally { db.close(); }
      }
      const {info,flags,incomplete}=cached;
      const rows=filter==="incomplete" ? incomplete : filter==="flagged" ? flags :
        new Map([...flags].filter(([,v])=>filter==="inside" ? v.inside>0 : v.inside===0));
      return {available:true,info,rows};
    }
  } catch (error) {
    signal.throwIfAborted();
    if (filter) console.error("Cannot check local sewer records",error);
  }
  if (filter) throw new EvidenceError(422,"Local sewer checks are unavailable for this district. Clear the sewer filter to see other sites.");
  return {available:false};
}
