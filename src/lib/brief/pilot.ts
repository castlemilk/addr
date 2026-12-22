import { australian } from "../updates/model";
import { shift } from "./week";

export const stages=["saved","returned","changed","opened"] as const;
export type Stage=typeof stages[number];
export type Pilot={start:string; stage:Stage};

export function parsePilot(raw:string|null):Pilot|null {
  if (!raw) return null;
  try {
    const {start,stage}=JSON.parse(raw);
    if (/^\d{4}-\d\d-\d\d$/.test(start) && shift(start,0)===start && stages.includes(stage)) return {start,stage};
  } catch { /* Leave malformed data untouched until the reader opts in. */ }
  return null;
}

// One browser can contribute at most one result. Store no place, item,
// participant ID, visit log or click times. Day zero is the day of consent.
export function advance(pilot:Pilot,today:string,reviewedAt:number,stage:Stage):Pilot {
  if (today<=pilot.start || today>shift(pilot.start,30) || australian.format(reviewedAt)>=today ||
    stages.indexOf(stage)<=stages.indexOf(pilot.stage)) return pilot;
  return {...pilot,stage};
}

export function outcome(pilot:Pilot,today:string) {
  const {stage}=pilot;
  return {
    study:"addr-brief-30d-v1",
    complete:today>shift(pilot.start,30),
    returned:stage!=="saved",
    shownChange:stage==="changed" || stage==="opened",
    openedChange:stage==="opened",
  };
}
