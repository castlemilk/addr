import { readFile } from "node:fs/promises";
import path from "node:path";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { ServiceArea, ServiceAreas, ServiceAreaSource } from "../gen/property/v1/evidence_pb";
import type { Shape } from "./explorer/types";
import { pointInRoof, pointOnBoundary } from "./roof-annotations";
import { verifiedLayer } from "./design/local-layer";

export type AreaSummary=PlainMessage<ServiceAreas>;
type Row=PlainMessage<ServiceArea>;
type Tile={bounds:number[];areas:[number,Shape[]][]};
type Index={
  schema:number;
  sources:PlainMessage<ServiceAreaSource>[];
  grid:number[];
  records:Omit<Row,"relation">[];
  cells:Tile[];
};

const folder=path.join("data","vicmap","service-areas");
const attribution="State of Victoria · Electricity Distributor and Water Corporations · clipped by addr";
const note="These approximate areas describe jurisdictions at the address pin. Several roles can overlap. Check the provider for actual service, connections and asset locations. Map edges are clipped.";
const layers=["electricity_distributor","water_corp"];

function parse(raw:Buffer) {
  const data:Index=JSON.parse(raw.toString("utf8"));
  const {grid,sources,cells,records}=data;
  const [w,s,e,n]=grid;
  if(data.schema!==1 || grid.length!==4 || !grid.every(Number.isSafeInteger) || w>=e || s>=n ||
    cells.length!==(e-w)*(n-s) || !records.length || sources.length!==layers.length ||
    layers.some(layer=>!sources.some(row=>row.layer===layer) || !records.some(row=>row.layer===layer))) {
    throw new Error("Invalid service area index");
  }
  for(const row of sources) {
    if(!/^https:\/\//.test(row.url) || !row.download.startsWith("https://opendata.maps.vic.gov.au/geoserver/wfs?") ||
      !Number.isFinite(Date.parse(row.retrieved)) || !/^[a-f0-9]{64}$/.test(row.sha256) ||
      (row.licence!=null && !row.licence.startsWith("https://creativecommons.org/"))) throw new Error("Invalid service area source");
  }
  if(records.some(r=>!layers.includes(r.layer) || !Number.isSafeInteger(r.id) || r.id<=0 || !r.name || !r.role)
      || new Set(records.map(r=>r.layer+"/"+r.id)).size!==records.length) throw new Error("Invalid service area record");
  return data;
}

const read=verifiedLayer(parse);
type Pin={lon:number;lat:number};

// Longitude and latitude are the same coordinates as the source features.
// The small tolerance is for arithmetic on a boundary, not a search radius.
export function relationAt(polygons:Shape[],pin:Pin):string {
  const point=[pin.lon,pin.lat],epsilon=1e-12;
  for(const polygon of polygons) {
    if(polygon.some(ring=>pointOnBoundary(point,ring,epsilon))) return "boundary";
    if(pointInRoof(point,polygon[0],polygon.slice(1),epsilon)) return "inside";
  }
  return "nearby";
}

function at(data:Index,version:string,pin:Pin) {
  const [w,s,e,n]=data.grid;
  const x=Math.floor(pin.lon*100),y=Math.floor(pin.lat*100);
  if(!(x>=w && x<e && y>=s && y<n)) return;
  const {bounds,areas}=data.cells[(y-s)*(e-w)+x-w];
  const [west,south,east,north]=bounds;
  if(!(west<pin.lon && south<pin.lat && east>pin.lon && north>pin.lat) ||
      new Set(areas.map(([i])=>i)).size!==areas.length) throw new Error("Invalid service area window");
  const rows=areas.map(([i,polygons])=>{
    const meta=data.records[i];
    if(!meta || !polygons.length || polygons.some(p=>!p.length || p.some(r=>r.length<4 ||
      r[0][0]!==r.at(-1)![0] || r[0][1]!==r.at(-1)![1] ||
      r.some(([lon,lat])=>!(lon>=west && lon<=east && lat>=south && lat<=north))))) {
      throw new Error("Invalid service area geometry");
    }
    const area:Row={...meta,relation:relationAt(polygons,pin)};
    return {area,geometry:{type:"MultiPolygon" as const,coordinates:polygons}};
  });
  const summary:AreaSummary={version,bounds,areas:rows.map(r=>r.area),sources:data.sources,attribution,note};
  return {summary,rows};
}

export async function serviceAreaLookup(directory=folder) {
  try {
    const sha=(await readFile(path.join(directory,"areas.sha256"),"utf8")).trim();
    const data=await read(path.join(directory,"areas.json"),sha);
    if(data) return (pin:Pin)=>at(data,sha.slice(0,24),pin);
  } catch {
    // Optional evidence must not prevent the rest of the property from loading.
  }
}

export async function serviceAreasAt(pin:Pin,directory=folder) {
  try {
    const find=await serviceAreaLookup(directory);
    return find?.(pin);
  } catch {
    return;
  }
}
