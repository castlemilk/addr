import type { PlainMessage } from "@bufbuild/protobuf";
import type { Geometry, Position } from "geojson";
import type { PinCheck } from "../gen/property/v1/evidence_pb";
import { nearestOnSegment } from "./segment";
import { horizontalMetres, searchScale } from "./geodesy";
import { pointInRoof } from "./roof-annotations";
import { ringArea, type ScenePoint as XY } from "./scene-types";

export type SitePinCheck = PlainMessage<PinCheck>;
type Pin = {lon:number;lat:number};

const valid = ([lon,lat]:Position) => Number.isFinite(lon) && Number.isFinite(lat) &&
  Math.abs(lon)<=180 && Math.abs(lat)<90;

// The register can attach several titles to the same outline. Only measure
// one distinct surface, preserving its separate parts and interior rings.
export function checkPin(pin:Pin,sites:Geometry[]):SitePinCheck|undefined {
  const shape=sites[0];
  const {lon,lat}=pin;
  if (!shape || sites.length!==1 || !valid([lon,lat]) || (shape.type!=="Polygon" && shape.type!=="MultiPolygon")) return;
  const pieces=shape.type==="Polygon" ? [shape.coordinates] : shape.coordinates;
  const {metresLon,metresLat}=searchScale([lon,lat,lon,lat]);
  const local=([x,y]:Position):XY=>[(x-lon)*metresLon,(y-lat)*metresLat];
  const origin:XY=[0,0];
  let inside=false;
  let closest:XY|undefined;
  let distance=Infinity;
  for (const piece of pieces) {
    if (!piece.length) return;
    const rings:XY[][]=[];
    for (const ring of piece) {
      const last=ring.at(-1);
      if (ring.length<4 || !last || !ring.every(valid) || last[0]!==ring[0][0] || last[1]!==ring[0][1]) return;
      const points=ring.map(local);
      // Translate to a vertex before the area sum. Otherwise even a
      // collinear ring far from the pin can leave a floating point residue.
      const [x0,y0]=points[0];
      if (!ringArea(points.map(([x,y])=>[x-x0,y-y0]))) return;
      rings.push(points);
      for (let i=1;i<points.length;i++) {
        const q=nearestOnSegment(origin,points[i-1],points[i]);
        const d=Math.hypot(...q);
        if (d<distance) { distance=d; closest=q; }
      }
    }
    // Classify the exact boundary from the segment distance below.
    if (pointInRoof(origin,rings[0],rings.slice(1),0)) inside=true;
  }
  if (!closest) return;
  const nearestEdge={lon:lon+closest[0]/metresLon,lat:lat+closest[1]/metresLat};
  const edgeDistanceM=horizontalMetres([lon,lat],[nearestEdge.lon,nearestEdge.lat]);
  return {relation:distance<1e-7 ? "boundary" : inside ? "inside" : "outside",
    edgeDistanceM:Math.round(edgeDistanceM*1000)/1000,nearestEdge};
}
