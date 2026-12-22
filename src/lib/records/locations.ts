import type { Geometry, Position } from "../annotations/model";
import { localMercator } from "../local-mercator";
import type { Reading } from "./types";

export const waterEntry = "observed.runoff.entry";
export function modelEntries(rows: Reading[]) {
  return rows.flatMap(r => r.dimension === "runoff" && /^entry\.\d+$/.test(r.key) && r.geometry?.type === "Point" ?
    [{field:r,position:r.geometry.coordinates,id:r.key.slice(6)}] : []);
}

// Match in the same local metres used by the ground model. Do not snap the
// observed point or mistake a negative report, flag or outline for a sighting.
export function nearestEntry(entries:ReturnType<typeof modelEntries>,value?:string,shape?:Geometry) {
  if (value !== "true" || shape?.type !== "Point") return;
  const [lon,lat] = shape.coordinates;
  const {project} = localMercator({lon,lat});
  let result:{id:string;field:Reading;position:Position;metres:number} | undefined;
  for (const entry of entries) {
    const metres = Math.hypot(...project(...entry.position));
    if (Number.isFinite(metres) && (!result || result.metres > metres)) result = {...entry,metres};
  }
  return result;
}

export function distanceLabel(metres:number) {
  return metres < .05 ? "Under 0.1 m" : metres.toLocaleString("en-AU",{maximumFractionDigits:1})+" m";
}
