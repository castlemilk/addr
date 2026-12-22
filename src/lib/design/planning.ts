import type { Shape } from "../explorer/types";
import type { Calculate } from "./offsets";
import { overlapArea } from "../roof-surface";
import { ringArea } from "../scene-types";
import { relation, shapeArea, worldGeometry, type Frame, type XY } from "./geometry";
import type { Envelope, Planning, Setbacks } from "./types";

export function planArea(frame:Frame, evidence:Planning, settings:Setbacks, calculate?:Calculate) {
  const {setbackM,streetSetbackM,avoidCodes} = settings;
  const controls = evidence.controls.map(c=>c.geometry ? frame.project(c.geometry) : []);
  const streets = evidence.streetEdges.flatMap(s=>s.geometry ? [s.geometry.coordinates.map(frame.local)] : []);
  const avoid = controls.flatMap((parts,i)=>avoidCodes.includes(evidence.controls[i].code) ? parts : []);
  const inset = !!(setbackM || streetSetbackM);
  const changed = inset || !!avoid.length;
  const lot = frame.lots, lotM2 = frame.site.lotM2;
  if (changed && !calculate) throw Error("Sketch geometry is still loading.");
  const {interior,remaining} = changed && calculate ? calculate(lot,streets,avoid,settings) : {interior:lot,remaining:lot};
  const insideM2 = inset ? Math.min(lotM2,shapeArea(interior)) : lotM2;
  const remainingM2 = avoid.length ? Math.min(insideM2,shapeArea(remaining)) : insideM2;
  const summary = {...settings,remainingM2,setbackAreaM2:lotM2-insideM2,avoidedAreaM2:insideM2-remainingM2,
    remaining:changed ? worldGeometry(frame,remaining) : frame.site.lot};
  return {controls,streets,roads:evidence.streetEdges.filter(e=>e.geometry).map(e=>e.road),remaining,summary,changed};
}

export type PlanArea = ReturnType<typeof planArea>;

export function checkSketch(frame:Frame, plan:Planning, area:PlanArea, points:XY[]) {
  const clip = points.length ? overlapArea(points,[]) : undefined;
  const size = ringArea(points);
  const overlap = (shapes:Shape[]) => {
    if (!clip) return null;
    const common = shapes.reduce((sum,[ring,...holes])=>sum+clip(ring,holes),0);
    return common<1e-7 ? 0 : size-common<1e-7 ? size : common;
  };
  const planning = {...plan,controls:plan.controls.map((c,i)=>({...c,proposalM2:overlap(area.controls[i])}))};
  const common = overlap(area.remaining);
  const nearest = (lines:XY[][]) => points.length && lines.length ? relation(lines,[[points]]).distanceM : null;
  const envelope:Envelope = {
    ...area.summary,
    proposalOutsideM2:common==null ? null : size-common,
    nearestEdgeM:nearest(frame.lots.flat().map(ring=>[...ring,ring[0]])),
    nearestStreetM:nearest(area.streets),
  };
  return {planning,envelope};
}
