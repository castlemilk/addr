import { createHash } from "node:crypto";
import type { MultiPolygon, Polygon } from "geojson";
import { ELEVATION_NOTE, ELEVATION_SOURCE } from "../elevation";
import { withGroundSampler } from "../elevation-store";
import { EvidenceError } from "../explorer/evidence-error";
import { RESERVE_SOURCE, ROAD_SOURCE } from "../explorer/street";
import type { Address } from "../geo-engine";
import { districtFile } from "../mooroolbark";
import { propertyMapping } from "../property-register";
import { groundAt } from "../scenarios/study";
import { surroundingsAt } from "../surroundings";
import { groundFrame, point } from "./frame";
import { surroundingRunoff } from "./runoff";
import { streetSection } from "./section";
import type { GroundFeature, GroundQuery, SectionReport } from "./types";

export async function readGroundSection(address:Address,district:boolean,q:GroundQuery):Promise<SectionReport> {
  const mapping=propertyMapping(address,district ? districtFile : undefined);
  const lot=mapping?.outlines.features.find(f=>f.properties?.role==="property")?.geometry;
  if(!mapping?.surfaceKey || !mapping.elevation || lot?.type!=="Polygon") {
    throw new EvidenceError(422,"A single registered outline with ground estimates is required.");
  }
  const {surfaceKey,elevation,street=[]}=mapping;
  const buildings:(Polygon|MultiPolygon)[]=mapping.outlines.features.flatMap(({properties,geometry})=>
    properties?.role==="building" && properties.supported &&
    (geometry.type==="Polygon" || geometry.type==="MultiPolygon") ? [geometry] : []);
  const nearby=street.length ? await surroundingsAt(address) : undefined;
  const vicmapVersion=nearby?.summary.version;
  const version=createHash("sha256").update(JSON.stringify([
    "section-3",address.uuid,surfaceKey,lot,elevation.version,street,buildings,vicmapVersion,
  ])).digest("hex").slice(0,24);
  if(q.version!=null && version!==q.version)throw new EvidenceError(422,"The ground section sources have changed. Reload the address.");
  const frontages=street.map((s,i)=>({number:i+1,name:s.name,roadPfi:String(s.roadId),lengthM:s.length,
    stripWidthM:s.strip?.width,start:point(s.front[0]),end:point(s.front[1])}));
  if(q.frontage!=null && !frontages[q.frontage-1])throw new EvidenceError(422,"Choose a frontage listed for this address.");
  const frontage=q.frontage ?? frontages.slice().sort((a,b)=>b.lengthM-a.lengthM)[0]?.number;
  const frame=groundFrame(lot,buildings,origin=>groundAt(origin,elevation.version));
  const features:GroundFeature[]=[{kind:"lot",geometry:lot},...buildings.map(geometry=>({kind:"building",geometry}))];
  const {alongPercent=50,excessMm=10,includeMap=false,marginM=40}=q;
  const section=frontage ? streetSection(frame,street[frontage-1],alongPercent,nearby,features) : undefined;
  const runoff=q.includeUpstream && frame.sample ?
    withGroundSampler(frame.origin,elevation.version,sample=>surroundingRunoff(frame,excessMm,includeMap,marginM,sample)) :
    surroundingRunoff(frame,excessMm,includeMap,marginM);
  const hasFootprint=buildings.length>0;
  const notes=[ELEVATION_NOTE,
    "A straight section measures estimated ground. Kerbs, entrances and floor heights are unknown.",
    "Runoff follows the steepest of eight downhill directions on bare terrain. The model stops at flats, tied slopes, lot exits and first mapped building contact.",
    "Only exterior ground contributes. Drains, walls, surface materials, travel time and local rain are unknown. Do not add these litres to the site rain balance or infer flood depth."];
  if(runoff?.upstream) {
    const u=runoff.upstream;
    notes.push("Upstream totals include the selected window. Shift tests cover the window alone. Extra cells follow the same terrain and first-entry rule.");
    if(u.terrainGaps || u.reachedCellLimit || u.reachedDistanceLimit)notes.push("The upstream search is incomplete. Additional ground may contribute.");
  }
  if(runoff?.comparison)notes.push("The 40 m and 80 m windows overlap. Compare their estimates separately.");
  if(!hasFootprint)notes.push("No supported building outline. Paths may cross unmapped structures.");
  if(runoff && !runoff.shifts.length)notes.push("Insufficient terrain for all three shifted windows. No grid sensitivity range is available.");
  if(runoff && !runoff.upstream && (runoff.entries.some(e=>e.atEdge) || runoff.shifts.some(s=>s.atEdge)))notes.push("Some contributing areas reach the window edge and may extend farther.");
  if(section?.samples.some(s=>s.groundAhd==null))notes.push("Ground gaps interrupt this profile. Heights and falls across gaps are withheld.");
  const sources=[ELEVATION_SOURCE,...new Set(mapping.sources.map(s=>s.url))];
  if(frontages.length)sources.push(ROAD_SOURCE,RESERVE_SOURCE);
  return {uuid:address.uuid,version,surfaceKey,elevationVersion:elevation.version,vicmapVersion,frontages,frontage,alongPercent,
    section,sectionUnavailable:section ? undefined : !frontage ? "No supported street frontage on this lot." :
      "No single continuous section here. Move along the frontage.",
    runoff,runoffUnavailable:runoff ? undefined :
      `Runoff needs a continuous terrain grid across a lot up to 192 m wide or long and ${marginM} m of surrounding ground.`,
    hasFootprint,features:includeMap ? features : [],notes,sources,
    attribution:"Vicmap Elevation, Property, Transport and Basemaps © State of Victoria, Department of Transport and Planning · CC BY 4.0. Sections and runoff estimates by addr."+
      (hasFootprint ? " Microsoft Global ML Building Footprints." : "")};
}
