import { createHash } from "node:crypto";
import { addressByKey } from "../address-details";
import { EvidenceError } from "../explorer/evidence-error";
import { propertyContext } from "../explorer/property";
import { projectPolygons } from "../studio-site";
import type { SiteGeometry, SiteRecordJson } from "../sites/types";
import { compare, lighting, lotFrame, photoCoverage, screenLot } from "./measure";
import { inspectPair, visitPairs, type Pair } from "./read";

type Site={id:number;lot:SiteGeometry;record:SiteRecordJson};
type Coverage=NonNullable<SiteRecordJson["photoCoverage"]>;
type Counts={rows:Map<number,Coverage>;candidates?:Set<number>};

// A Coverage object lives only as long as its district and verified pair.
// Recheck all inputs, including the current outlines, before reusing counts.
// Neither cache holds image bytes.
let counts=new Map<string,Counts>();
const reviewed=new WeakMap<Coverage,{geometry:string;result:Coverage}>();

async function inspect(uuid:string,coverage:Coverage,pair:Pair,signal:AbortSignal,prepare:()=>ReturnType<typeof compare>):Promise<Coverage> {
  const found=addressByKey(uuid);
  if ("error" in found) throw new EvidenceError(422,"The representative address is unavailable. Retry with the current register.");
  const {data}=await propertyContext(found.address,signal,found.district);
  const geometry=createHash("sha256").update(JSON.stringify([uuid,data.address.lon,data.address.lat,
    data.items.map(({group,kind,shape,rings})=>[group,kind,shape,rings])])).digest("hex");
  const cached=reviewed.get(coverage);
  if (cached?.geometry===geometry) return cached.result;
  const history=inspectPair(data,pair,prepare())?.history;
  const total=history?.areas[0];
  if (!history?.version || !total || history.coveragePercent!==coverage.coveragePercent ||
      total.sampledM2!==coverage.sampledM2 || total.litM2!==coverage.litM2 || total.sharedM2!==coverage.sharedM2) {
    throw new EvidenceError(422,"The photo search and property outlines disagree. Check the current district release.");
  }
  const result=history.spots.length && total.flaggedM2!=null
    ? {...coverage,review:{addressUuid:uuid,version:history.version,flaggedM2:total.flaggedM2,spots:history.spots}}
    : coverage;
  reviewed.set(coverage,{geometry,result});
  return result;
}

export async function districtPhotos(release:string,entries:Site[],signal:AbortSignal,review=false) {
  const latest=new Map<string,Counts>();
  const rows=new Map<number,Coverage>();
  const addresses=review ? new Map(entries.map(e=>[e.id,e.record.addresses[0].uuid])) : undefined;
  await visitPairs(signal,async pair=>{
    const {version,origin,frame,views}=pair;
    let prepared:ReturnType<typeof compare>|undefined;
    const prepare=()=>prepared??=compare(frame,...views);
    const key=release+"/"+version;
    let matches=counts.get(key);
    if (!matches || (review && !matches.candidates)) {
      matches={rows:new Map(),candidates:review ? new Set() : undefined};
      const comparison=review ? prepare() : undefined;
      const {quality}=comparison??lighting(...views);
      const captures=views.map(v=>v.info);
      for (const {id,lot} of entries) {
        const shapes=projectPolygons(lot,origin.lon,origin.lat);
        if (shapes.length!==1) continue;
        const region=lotFrame(frame,shapes[0]);
        if (!region) continue;
        const result=comparison ? screenLot(frame,region,comparison) : {coverage:photoCoverage(frame,region,quality),candidate:false};
        if (result.coverage) matches.rows.set(id,{captures,...result.coverage});
        if (result.candidate) matches.candidates?.add(id);
      }
    }
    latest.set(key,matches);
    for (const [id,value] of matches.rows) {
      // Use the single grid with most shared area. As in the viewer, the
      // first verified report wins ties. Never add overlapping tiles.
      if ((rows.get(id)?.sharedM2??-1)>=value.sharedM2) continue;
      const uuid=addresses?.get(id);
      signal.throwIfAborted();
      rows.set(id,uuid && matches.candidates?.has(id) ? await inspect(uuid,value,pair,signal,prepare) : value);
    }
  });
  counts=latest;
  if (!rows.size) throw new EvidenceError(422,"No verified photo pairs overlap this district. Clear the photo filters to see other sites.");
  const version=createHash("sha256").update(JSON.stringify([[...latest.keys()],[...rows]])).digest("hex").slice(0,24);
  const all=[...rows.values()];
  return {rows,info:{version,coveredSites:rows.size,fullSites:all.filter(m=>m.coveragePercent===100).length,
    litSites:all.filter(m=>m.litM2>0).length}};
}
