import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fingerprint } from "../explorer/index-read";
import { levelColumns, screenLevels, type LevelInput } from "./service-levels";
import { communityCandidates } from "./community";
import { utilityAttributes, utilityFields } from "./utility-fields";
import type { Assessment } from "../sites/types";
import { boundsOf, clipRoutes, relation, type Bounds, type Frame, type XY } from "./geometry";
import type { RecordLine, ServiceSource, Utilities } from "./types";

// The allowlist is also the boundary of what can leave the local reader.
// No retired assets, speculative gas positions, connection claims or depths.
const water = "Yarra Valley Water";
const layers = [
  ["mw_drains_survey_2021","drain","Survey drain · 2021","Melbourne Water",30],
  ["vic_watercourses","drain","Surface channel","Vicmap Hydro",30],
  ["vic_easements_approved","easement","Approved easement","Vicmap Property",30],
  ["vic_easements_proposed","easement","Proposed easement","Vicmap Property",30],
  ["yvw_sewer_pipes","sewer","Sewer pipe",water,30],
  ["yvw_sewer_branches","sewer","Sewer branch",water,2],
  ["yvw_sewer_access","sewer","Sewer access",water,30],
  ["yvw_water_pipes","water","Water main",water,30],
  ["yvw_water_service_lines","water","Water service",water,2],
  ["yvw_water_hydrants","water","Hydrant",water,30],
  ["yvw_recycled_pipes","water","Recycled water main",water,30],
  ["yvw_recycled_service_lines","water","Recycled water service",water,2],
  ["ga_power_lines","power","66 kV overhead line","Geoscience Australia",30],
] as const;

const retrieved = "2026-12-13";
export const utilitySnapshot = path.join("data","infrastructure","mooroolbark",retrieved,"Mooroolbark.gpkg");
const digest = "9146f29b3fd20128356a7dbce1dcb577ea7c34a3ab03ee9bd2f8945034b19e34";

// This frozen GeoPackage contains only little-endian, 2D WGS84 geometries in
// these layers. Reject any other layout instead of inventing coordinates.
export function readPaths(bytes: Uint8Array): XY[][] {
  const data = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  if (data.getUint16(0)!==0x4750 || data.getUint8(2)!==0 ||
      ![1,3].includes(data.getUint8(3)) || data.getInt32(4,true)!==4326) throw Error("Unexpected utility geometry");
  let offset = bytes[3]===3 ? 40 : 8;
  function uint() {
    const n = data.getUint32(offset,true);
    offset += 4;
    return n;
  }
  function type() {
    if (bytes[offset++]!==1) throw Error("Unexpected byte order");
    return uint();
  }
  function point(): XY {
    const x = data.getFloat64(offset,true), y = data.getFloat64(offset+8,true);
    offset += 16;
    if (!(Math.abs(x)<=180 && Math.abs(y)<=90)) throw Error("Invalid utility coordinate");
    return [x,y];
  }
  function line() {
    const n = uint();
    if (n<2 || n>(bytes.length-offset)/16) throw Error("Invalid path");
    return Array.from({length:n},point);
  }
  const kind = type();
  let paths: XY[][];
  if (kind===1) paths = [[point()]];
  else if (kind===2) paths = [line()];
  else if (kind===5) {
    const n = uint();
    if (n<1 || n>(bytes.length-offset)/41) throw Error("Invalid multi-path");
    paths = Array.from({length:n},() => {
      if (type()!==2) throw Error("Expected a line");
      return line();
    });
  } else throw Error("Unsupported utility geometry");
  if (offset!==bytes.length) throw Error("Trailing utility data");
  return paths;
}

function unavailable(note: string): Utilities {
  return { available:false, records:[], observations:[], sources:[], partial:false, retrieved:"", catchment:"", sewerBasin:"", electricityArea:"", note };
}

export function searchBounds(frame: Frame, radius=31): Bounds {
  const nearby = boundsOf(frame.lots,radius);
  const [west,south] = frame.world([nearby.west,nearby.south]);
  const [east,north] = frame.world([nearby.east,nearby.north]);
  return {west,south,east,north};
}

export function nearbyRecord(source: Pick<ServiceSource,"layer"|"group"|"label"|"provider"|"radiusM">, routes: XY[][], frame: Frame, window: Bounds,
  fields: Pick<RecordLine,"sourceId"|"inset"|"flag"|"attributes">): RecordLine | undefined {
  const paths = clipRoutes(routes,window);
  if (!paths.length) return;
  const hit = relation(paths.map(p => (p.type==="Point" ? [p.coordinates] : p.coordinates).map(frame.local)),frame.lots);
  if (hit.distanceM>source.radiusM) return;
  const {layer,group,label,provider} = source;
  return {layer,group,label,provider,...fields,paths,...hit};
}

export function nearest(a: RecordLine,b: RecordLine) {
  return a.distanceM-b.distanceM || (b.insideM??0)-(a.insideM??0) || a.sourceId.localeCompare(b.sourceId);
}

export function utilitySources(db:DatabaseSync) {
  const notes = db.prepare("SELECT source_url,attribution,limitations,query_day FROM source_notes WHERE layer=?");
  return layers.map(([layer,group,label,provider,radiusM])=>{
    const note = notes.get(layer);
    if (!note || note.query_day!==retrieved) throw Error("Utility layer is missing its release notes");
    const survey = layer==="mw_drains_survey_2021";
    return {
      layer,group,label,provider,radiusM,retrieved,available:true,community:false,sha256:digest,
      sourceDate:survey ? "2021-10-11" : "",
      sourceCrs:survey ? "EPSG:28355" : provider===water ? "EPSG:7855" : group==="power" ? "EPSG:7844" : "EPSG:4326",
      url:String(note.source_url), limitations:String(note.limitations),
      credit:layer.startsWith("vic_") ? provider+" © State of Victoria, Department of Transport and Planning" : String(note.attribution),
      reuse:survey ? "Local review only. Reuse terms unconfirmed." : provider===water ?
        "Prior written consent required for materials for sale." : "CC BY 4.0",
    } satisfies ServiceSource;
  });
}

export function utilitySitePins(db:DatabaseSync,register:string) {
  const sites=new Map<number,boolean>();
  for (const {site_pfi,site_has_inset} of db.prepare(`SELECT site_pfi, site_has_inset
      FROM address_lookup JOIN addr_site_outlines USING(site_pfi)
      WHERE address_pfi=site_pfi AND register_version=? AND cut_to_window=0`).iterate(register)) {
    sites.set(Number(site_pfi),site_has_inset===1);
  }
  return sites;
}

function inspect(db: DatabaseSync, frame: Frame, {release,uuid}: Assessment, window: Bounds): Utilities {
  const addresses = frame.site.addresses;
  const selected = addresses.find(a => a.uuid===uuid || a.local?.uuid===uuid) ?? addresses[0];
  const site = addresses[0].id;
  const pin = db.prepare(`SELECT site_has_inset, drain_catchment_at_pin, sewer_basin_at_pin, electricity_area_at_pin
    FROM address_lookup JOIN addr_site_outlines USING (site_pfi)
    WHERE address_pfi=? AND site_pfi=? AND register_version=? AND cut_to_window=0`).get(selected.id,site,release.register);
  if (!pin) return unavailable("The utility snapshot does not match this district outline.");
  const {west,south,east,north} = window;
  const [w,s,e,n] = release.bounds;
  const partial = west<w || south<s || east>e || north>n;
  const records: RecordLine[] = [];
  const sewer: (LevelInput & {record:RecordLine})[]=[];
  const sources=utilitySources(db);
  for (const source of sources) {
    const {layer}=source;
    // Only static layer names above are interpolated. The R-tree bounds the
    // candidates, then exact segment distances remove box-corner false hits.
    const fields = utilityFields[layer];
    const checks=levelColumns(layer);
    const attributes = [...Object.keys(fields),...checks].map(name=>", f."+name).join("");
    const flag = layer.endsWith("_service_lines") ? "f.dry_tap_flag" : "NULL";
    const channel = layer==="vic_watercourses" ? "AND f.water_class IN ('drain','channel_drain')" : "";
    const rows = db.prepare(`SELECT f.source_id, f.geom, m.passes_inset, ${flag} AS flag${attributes}
      FROM rtree_${layer}_geom r JOIN ${layer} f ON f.gpkg_rowid=r.id
      LEFT JOIN site_line_matches m ON m.site_pfi=? AND m.layer=? AND m.source_id=f.source_id
      WHERE r.maxx>=? AND r.minx<=? AND r.maxy>=? AND r.miny<=? ${channel}`);
    for (const row of rows.iterate(site,layer,west,east,south,north)) {
      if (!(row.geom instanceof Uint8Array)) throw Error("Missing utility geometry");
      const paths=readPaths(row.geom);
      const record = nearbyRecord(source,paths,frame,window,{
        sourceId:String(row.source_id),attributes:utilityAttributes(fields,row),
        inset:pin.site_has_inset!==1 || row.passes_inset==null ? null : Boolean(row.passes_inset),
        flag:row.flag==="yes" ? "Dry tap recorded" : row.flag==="unknown" ? "Tap status unknown" : "",
      });
      if (!record) continue;
      records.push(record);
      if (checks.length) sewer.push({layer,record,paths,row});
    }
  }
  const levels=screenLevels(db,sewer,release,readPaths);
  levels?.checks.forEach((check,i)=>{sewer[i].record.levelCheck=check;});
  return { available:true, levelMethod:levels?.method, records:records.sort(nearest), observations:[], sources, partial, retrieved,
    catchment:String(pin.drain_catchment_at_pin??""), sewerBasin:String(pin.sewer_basin_at_pin??""),
    electricityArea:String(pin.electricity_area_at_pin??""),
    note:"Local review only. Shown within 30 m of the lot, branches and services within 2 m. Routes are incomplete and may be offset. Depths, connections, local power circuits and legal easement widths are unknown." };
}

export async function verifiedUtilities() {
  if (process.env.ADDR_LOCAL_UTILITIES!=="1") return;
  const file=path.resolve(utilitySnapshot);
  if (await fingerprint(file)!==digest) return;
  return {file,digest,retrieved,layers};
}

export async function readUtilities(frame: Frame, assessment: Assessment): Promise<Utilities> {
  if (process.env.ADDR_LOCAL_UTILITIES!=="1") return unavailable("The local utility snapshot is disabled.");
  try {
    const snapshot=await verifiedUtilities();
    if (!snapshot) return unavailable("This utility snapshot has changed and needs verification.");
    const {file}=snapshot;
    const window = searchBounds(frame);
    const db = new DatabaseSync(file,{readOnly:true});
    let result: Utilities;
    try { result = inspect(db,frame,assessment,window); }
    finally { db.close(); }
    if (!result.available) return result;
    const community = await communityCandidates(path.dirname(file),window,retrieved);
    for (const {source,candidates} of community) {
      result.sources.push(source);
      for (const {points,sourceId,attributes} of candidates) {
        const observation = nearbyRecord(source,[points],frame,window,{sourceId,attributes,inset:null,flag:""});
        if (observation) result.observations.push(observation);
      }
    }
    result.observations.sort(nearest);
    return result;
  } catch (error) {
    console.error("Cannot read the local utility snapshot",error);
    return unavailable("The local utility snapshot could not be read.");
  }
}
