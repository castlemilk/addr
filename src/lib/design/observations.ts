import { draftKeys } from "./draft";
import { nearestOnSegment, type XY } from "./geometry";
import { recordKey } from "./layers";
import { home, projection, type Landscape } from "./scene";
import type { DesignDetail, RecordLine, ServiceSource } from "./types";

export type CheckTarget =
  | { record:RecordLine; source:ServiceSource }
  | { outlet:XY };

export type Observation = {
  point:XY;
  note:string;
  savedAt:string;
  basis:string;
  distanceM:number;
};

// Each verified address has its own local observations, even on shared lots.
// Keep the reference version outside the key so a changed source or outlet
// is visible to the person comparing it with an earlier observation.
export function observationReference(data:DesignDetail, scene:Landscape, target:CheckTarget) {
  const {frame} = scene;
  const service = "record" in target;
  const id = service ? recordKey(target.record) : "outlet";
  const key = "addr.observation.v1."+draftKeys(data)[0]+"."+encodeURIComponent(id);
  const basis = service ? target.source.sha256 : frame.world(target.outlet).map(n=>n.toFixed(8)).join(",");
  const paths = service ? frame.paths(target.record) : [[target.outlet]];
  return {key,basis,paths};
}

// A Fieldwork image point is normalised from the top left. Use the actual
// north-up camera for both directions. Browser zoom and pixel density cancel.
export function checkPlan(scene:Landscape, paths:XY[][], saved?:XY) {
  const size = {width:1000,height:900};
  const anchors = paths.flat();
  if (saved) anchors.push(scene.frame.local(saved));
  const camera = projection(scene,size,home(scene,"plan"),[],anchors);
  function imagePoint(world:XY):XY {
    const [x,y] = camera.point(scene.frame.local(world));
    return [x/size.width,y/size.height];
  }
  function worldPoint([x,y]:XY) {
    return scene.frame.world(camera.flat([x*size.width,y*size.height]));
  }
  return {camera,imagePoint,worldPoint};
}

export function nearestReference(point:XY, paths:XY[][]) {
  let nearest: {position:XY;distanceM:number} | undefined;
  for (const path of paths) for (let i=0;i<path.length;i++) {
    const a = path[i], b = path[i+1];
    const position = b ? nearestOnSegment(point,a,b) : a;
    const distanceM = Math.hypot(position[0]-point[0],position[1]-point[1]);
    if (distanceM<(nearest?.distanceM??Infinity)) nearest = {position,distanceM};
  }
  return nearest;
}

// Local field notes never enter a Fieldwork review, address analysis or API
// response. Refuse replacement if another tab has since changed this note.
export function readObservation(key:string) {
  try {
    const raw = localStorage.getItem(key);
    if (raw===null) return {raw};
    const value:Observation = JSON.parse(raw);
    const {point,note,basis,savedAt,distanceM} = value;
    if (Array.isArray(point) && point.length===2 && point.every(Number.isFinite) &&
      Math.abs(point[0])<=180 && Math.abs(point[1])<=90 &&
      typeof note==="string" && note.length<=1200 && typeof basis==="string" &&
      typeof savedAt==="string" && Number.isFinite(Date.parse(savedAt)) &&
      Number.isFinite(distanceM) && distanceM>=0) return {raw,value};
    return {raw,error:"This saved observation is unreadable. It has been kept."};
  } catch {
    return {error:"Cannot read local observations in this browser."};
  }
}

export function writeObservation(key:string, expected:string|null, next?:Observation) {
  try {
    if (localStorage.getItem(key)!==expected) return "Another tab changed this observation. Close and reopen it before editing.";
    if (next) localStorage.setItem(key,JSON.stringify(next));
    else localStorage.removeItem(key);
    return "";
  } catch {
    return "This browser could not store the change. Your last saved observation is unchanged.";
  }
}
