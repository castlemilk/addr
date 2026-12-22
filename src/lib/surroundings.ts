import path from "node:path";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { LineString, MultiPolygon, Polygon, Position } from "geojson";
import { localTangent } from "./geodesy";
import { nearestOnSegment } from "./segment";
import { contextKey as key, contextStats } from "./surroundings-view";
import type { PinSearchComparison, SurroundingFeature, Surroundings } from "../gen/property/v1/evidence_pb";
import { nearbyLayer, pinKey, verifiedLayer } from "./design/local-layer";

export type NearbyComparison=PlainMessage<PinSearchComparison>;
export type ContextSummary=PlainMessage<Surroundings>;
export type ContextRecord=PlainMessage<SurroundingFeature>;
export type ContextGeometry=LineString|Polygon|MultiPolygon;
type Match=Pick<ContextRecord,"layer"|"ufi"|"relation"|"distanceM">;
type Feature={record:Omit<ContextRecord,"relation"|"distanceM"|"nearestPoint">;geometry:ContextGeometry};
type Pin={lon:number;lat:number};
type Snapshot={
  schema:number;
  radiusM:number;
  bounds:number[];
  sources:ContextSummary["sources"];
  records:Feature[];
  pins:(Pin&{matches:Match[]})[];
};

const folder=path.join("data","vicmap","surroundings");
const credit="Vicmap Property and Vicmap Transport © State of Victoria, Department of Transport and Planning · CC BY 4.0 · selected and measured by addr";
const licence="https://creativecommons.org/licenses/by/4.0/";
const note="Approved ground parcels, ground road casements and transport lines near the registered pin. A pin intersection cannot confirm the property boundary, ownership, frontage or access.";
const layers=["parcel_view","road_casement_polygon","tr_road"];
const coordinate=([x,y]:Position)=>x>144 && x<146 && y> -39 && y< -37 && Number.isFinite(x) && Number.isFinite(y);
const polygon=(rings:Position[][])=>rings.length>0 && rings.every(ring=>ring.length>=4 && ring.every(coordinate) &&
  ring[0][0]===ring.at(-1)![0] && ring[0][1]===ring.at(-1)![1]);

function valid({record,geometry:g}:Feature) {
  if(![record.pfi,record.ufi].every(id=>typeof id==="string" && /^[1-9]\d*$/.test(id)))return false;
  switch(record.layer){
    case "parcel_view":return g.type==="MultiPolygon" && g.coordinates.length && g.coordinates.every(polygon);
    case "road_casement_polygon":return g.type==="Polygon" && polygon(g.coordinates);
    case "tr_road":return g.type==="LineString" && g.coordinates.length>=2 && g.coordinates.every(coordinate) &&
      typeof record.featureType==="string" && !!record.featureType && (record.name==null || typeof record.name==="string");
    default:return false;
  }
}

function parseSnapshot(bytes:Buffer) {
  const {schema,sources,records,pins,bounds,radiusM}:Snapshot=JSON.parse(bytes.toString("utf8"));
  const [w,s,e,n]=bounds;
  if(schema!==1 || radiusM!==120 || !pins.length || !records.length || bounds.length!==4 ||
    !coordinate([w,s]) || !coordinate([e,n]) || w>=e || s>=n ||
    !layers.every(l=>sources.some(source=>source.layer===l)))throw Error("Invalid Vicmap coverage");
  const offsets=new Map<string,number>();
  for(const source of sources) {
    const {layer,records:count}=source;
    const {searchParams:q}=new URL(source.download);
    const expected=offsets.get(layer) ?? 0;
    if(!layers.includes(layer) || !source.url.startsWith("https://discover.data.vic.gov.au/") ||
      !source.download.startsWith("https://opendata.maps.vic.gov.au/geoserver/wfs?") ||
      q.get("typeNames")!=="open-data-platform:"+layer || q.get("srsName")!=="EPSG:7855" ||
      q.get("startIndex")!==String(expected) || !Number.isSafeInteger(count) || count<1 ||
      !/^[a-f0-9]{64}$/.test(source.sha256) || !Number.isFinite(Date.parse(source.retrieved)))throw Error("Invalid Vicmap source");
    offsets.set(layer,expected+count);
  }
  const features=new Map<string,Feature>();
  for(const f of records) {
    const id=key(f.record);
    if(features.has(id) || !valid(f))throw Error("Invalid Vicmap record");
    features.set(id,f);
  }
  const index=new Map<string,Match[]>();
  for(const pin of pins) {
    const {matches,lon,lat}=pin;
    if(!coordinate([lon,lat]) || lon-.002<w || lon+.002>e || lat-.002<s || lat+.002>n ||
      index.has(pinKey(pin)) || new Set(matches.map(key)).size!==matches.length ||
      matches.some((m,i)=>!features.has(key(m)) || !Number.isFinite(m.distanceM) || m.distanceM<0 || m.distanceM>radiusM ||
        (i>0 && matches[i-1].distanceM>m.distanceM) || !["nearby","inside","boundary"].includes(m.relation) ||
        (m.relation!=="nearby" && m.distanceM!==0) || (m.layer==="tr_road" && m.relation==="inside"))) {
      throw Error("Invalid Vicmap neighbourhood");
    }
    index.set(pinKey(pin),matches);
  }
  return {features,index,sources,radiusM};
}

const city=nearbyLayer(parseSnapshot);
const tile=verifiedLayer(parseSnapshot,4);
const district=nearbyLayer(bytes=>{
  const {schema,scale,tiles}:{schema:number;scale:number;tiles:Record<string,string>}=JSON.parse(bytes.toString("utf8"));
  if (schema!==1 || !Number.isSafeInteger(scale) || scale<=0 || !Object.keys(tiles).length ||
      Object.values(tiles).some(id=>typeof id!=="string" || !/^[0-9a-f]{64}$/.test(id))) throw Error("Invalid Vicmap tile index");
  return {scale,tiles};
});

// Each tile carries whole geometries for its pins, including matches across
// tile boundaries. A missing or corrupt tile must never fall back to old data.
async function lookup({lon,lat}:Pin,directory:string) {
  const root=path.join(directory,"mooroolbark");
  const release=await district(root);
  if (!release) return city(directory);
  const {scale,tiles}=release.data;
  const hash=tiles[Math.floor(lon*scale)+"_"+Math.floor(lat*scale)];
  if (!hash) return city(directory);
  try {
    const data=await tile(path.join(root,"tiles",hash+".json"),hash);
    if (data) return {data,version:release.version};
  } catch {
    return;
  }
}

// The release determines membership and distance. Use the original full
// geometry to recover just the endpoint, including holes and detached parts.
export function contextEndpoint(frame:ReturnType<typeof localTangent>,geometry:ContextGeometry,match:Pick<Match,"relation"|"distanceM">) {
  if(match.relation!=="nearby")return;
  const paths=geometry.type==="LineString" ? [geometry.coordinates] :
    geometry.type==="Polygon" ? geometry.coordinates : geometry.coordinates.flat();
  const origin:[number,number]=[0,0];
  let closest:[number,number]|undefined;
  let squared=Infinity;
  for(const line of paths){
    let a=frame.project(line[0]);
    for(let i=1;i<line.length;i++){
      const b=frame.project(line[i]);
      const point=nearestOnSegment(origin,a,b);
      const d=point[0]**2+point[1]**2;
      if(d<squared){closest=point;squared=d;}
      a=b;
    }
  }
  // The importer rounds a separate ellipsoidal calculation to millimetres.
  if(closest && Math.abs(Math.sqrt(squared)-match.distanceM)<.001)return frame.unproject(closest);
}

export async function surroundingsAt(pin:Pin,directory=folder) {
  const loaded=await lookup(pin,directory);
  const hits=loaded?.data.index.get(pinKey(pin));
  if(!loaded || !hits)return;
  const {data,version}=loaded;
  const frame=localTangent(pin);
  const rows=hits.map(match=>{
    const {record,geometry}=data.features.get(key(match))!;
    return {record:{...record,...match,nearestPoint:contextEndpoint(frame,geometry,match)},geometry};
  });
  const summary:ContextSummary={
    version,radiusM:data.radiusM,...contextStats(rows.map(r=>r.record)),
    sources:data.sources,attribution:credit,licence,note,
  };
  return {summary,rows};
}

export type PinContext=Awaited<ReturnType<typeof surroundingsAt>>;

// A number can identify a parcel and a road in separate source layers.
// Partition whole records by the same layer.UFI key used by both maps.
export function compareSurroundings(local:PinContext,vicmap:PinContext):NearbyComparison|undefined {
  if(!local || !vicmap)return;
  const {version,radiusM}=local.summary;
  if(version!==vicmap.summary.version || radiusM!==vicmap.summary.radiusM)return;
  const here=new Set(local.rows.map(row=>key(row.record)));
  const there=new Set(vicmap.rows.map(row=>key(row.record)));
  return {version,radiusM,
    localOnly:[...here].filter(k=>!there.has(k)),
    shared:[...here].filter(k=>there.has(k)),
    vicmapOnly:[...there].filter(k=>!here.has(k))};
}
