import path from "node:path";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { LineString, Point } from "geojson";
import type { StormwaterAsset, StormwaterSummary } from "../gen/property/v1/evidence_pb";
import { nearbyLayer, pinKey } from "./design/local-layer";

export type CityDrains=PlainMessage<StormwaterSummary>;
export type DrainRecord=PlainMessage<StormwaterAsset>;
type Match=Pick<DrainRecord,"key"|"distanceM"|"nearestLon"|"nearestLat">;
type Asset={asset:Omit<DrainRecord,"distanceM"|"nearestLon"|"nearestLat">;geometry:LineString|Point};
type Pin={lon:number;lat:number};
type Release={
  schema:number;
  radiusM:number;
  sources:CityDrains["sources"];
  assets:Asset[];
  pins:(Pin&{matches:Match[]})[];
};
const folder=path.join("data","infrastructure","melbourne","stormwater");
const layers=["stormwater-pits","drainpipes","municipal-boundary"];
const origin="https://data.melbourne.vic.gov.au/";
const attribution="City of Melbourne · Stormwater Pits, Drainpipes and Municipal boundary · CC BY 4.0 · selected and measured by addr";
const note="Historical council records near the address pin. A pit number or a mapped line cannot confirm a connection, depth, direction of flow or capacity.";
const coord=([x,y]:number[])=>Number.isFinite(x) && Number.isFinite(y) && Math.abs(x)<=180 && Math.abs(y)<=90;
const positive=(n:number)=>Number.isSafeInteger(n) && n>0;

const read=nearbyLayer(bytes=>{
  const snapshot:Release=JSON.parse(bytes.toString("utf8"));
  const {sources,radiusM,assets,pins}=snapshot;
  if(snapshot.schema!==1 || radiusM!==60 || !pins.length || sources.length!==layers.length ||
      layers.some(id=>!sources.some(s=>s.layer===id)) || sources.some(s=>
        s.url!==origin+"explore/dataset/"+s.layer+"/" || !positive(s.records) ||
        s.download!==origin+"api/explore/v2.1/catalog/datasets/"+s.layer+"/exports/geojson" ||
        s.licence!=="https://creativecommons.org/licenses/by/4.0/legalcode" ||
        ![s.sha256,s.metadataSha256].every(v=>/^[a-f0-9]{64}$/.test(v)) ||
        ![s.retrieved,s.processed].every(t=>Number.isFinite(Date.parse(t))))) {
    throw Error("Invalid stormwater snapshot");
  }
  const records=new Map<string,Asset>();
  for(const row of assets) {
    const {asset:a,geometry:g}=row;
    const source=sources.find(s=>s.layer===a.layer);
    const isPit=a.layer==="stormwater-pits";
    if(!source || typeof a.key!=="string" || (!isPit && a.layer!=="drainpipes") || records.has(a.key) || !a.name ||
      !positive(a.sourceRow) || a.sourceRow>source.records ||
      (a.reference!==undefined ? !positive(a.reference) || a.key!==(isPit?"pit-":"pipe-")+a.reference :
        isPit || !/^pipe-local-[a-f0-9]{20}$/.test(a.key)) ||
      (isPit ? g.type!=="Point" || !coord(g.coordinates) :
        g.type!=="LineString" || g.coordinates.length<2 || !g.coordinates.every(coord)) ||
      [a.upstream,a.downstream].some(end=>end && (isPit || !positive(end.number) ||
        (end.endpointGapM!==undefined && (!Number.isFinite(end.endpointGapM) || end.endpointGapM<0)))) ||
      Object.values(a.attributes).some(v=>typeof v!=="string")) throw Error("Invalid stormwater record");
    records.set(a.key,row);
  }
  const index=new Map<string,Match[]>();
  for(const pin of pins) {
    const {matches}=pin;
    if(!coord([pin.lon,pin.lat]) || index.has(pinKey(pin)) ||
      new Set(matches.map(m=>m.key)).size!==matches.length ||
      matches.some((m,i)=>!records.has(m.key) || !coord([m.nearestLon,m.nearestLat]) ||
        !Number.isFinite(m.distanceM) || m.distanceM<0 || m.distanceM>radiusM ||
        (i>0 && m.distanceM<matches[i-1].distanceM))) throw Error("Invalid stormwater matches");
    index.set(pinKey(pin),matches);
  }
  return {sources,radiusM,records,index};
});

// Exact coordinates keep unit records on the same pin together. A moved
// address requires a new index. An empty verified list is still evidence.
export async function stormwaterAt(pin:Pin,directory=folder) {
  const loaded=await read(directory);
  const hits=loaded?.data.index.get(pinKey(pin));
  if(!loaded || !hits)return;
  const {data,version}=loaded;
  const rows=hits.map(hit=>{
    const {asset,geometry}=data.records.get(hit.key)!;
    return {asset:{...asset,...hit},geometry};
  });
  const pits=rows.filter(row=>row.geometry.type==="Point");
  const pipes=rows.filter(row=>row.geometry.type==="LineString");
  const summary:CityDrains={version,radiusM:data.radiusM,
    pits:pits.length,pipes:pipes.length,nearestPitM:pits[0]?.asset.distanceM,nearestPipeM:pipes[0]?.asset.distanceM,
    sources:data.sources,attribution,note};
  return {summary,rows};
}
