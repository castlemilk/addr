import type { PlainMessage } from "@bufbuild/protobuf";
import type { GetRainfallRequest, GetRainfallResponse, RecordedRain } from "../../gen/property/v1/rainfall_pb";
import type { Json } from "../sites/types";
import type { Frame } from "./geometry";
import type { EventInput, Proposal } from "./types";
import { runEvent, type GroundChange } from "./runoff";

export type RainQuery = PlainMessage<GetRainfallRequest>;
export type Rainfall = Json<PlainMessage<GetRainfallResponse>>;
export type RainDay = Rainfall["month"][number];
export type Gauge = Rainfall["gauges"][number];
export type RainInput = Json<PlainMessage<RecordedRain>>;
export type Observation = { data:Rainfall; hours:number };

export function recordParts(key:string) {
  const [gauge,date,raw,version,...rest]=key.split(":");
  const hours=Number(raw);
  if (rest.length || !/^[0-9]{6}[A-Z]?$/.test(gauge) || !/^\d{4}-\d{2}-\d{2}$/.test(date) ||
      !/^[0-9a-f]{24}$/.test(version) || !Number.isInteger(hours) || String(hours)!==raw || hours<1 || hours>24) return;
  return {gauge,date,hours,version};
}

export const selectedGauge = (data:Rainfall) => data.gauges.find(g=>g.id===data.gauge)!;

// An observation is a prefix of the fixed gauge day. Require the archive's
// own reference as well as the depth, even on restored browser links.
export function observation(data:Rainfall,hours:number,key?:string) {
  const sample=data.hours[hours-1];
  if (!sample?.rainRecord || sample.throughMm==null || (key!=null && key!==sample.rainRecord)) return;
  return {data,hours,rainMm:sample.throughMm,rainRecord:sample.rainRecord};
}

export function rainSource({data,hours}:Observation):RainInput {
  const station=selectedGauge(data);
  const stop=data.hours[hours-1];
  if (!stop?.rainRecord) throw Error("No checked reading at this hour");
  return {rainRecord:stop.rainRecord,gauge:station.id,name:station.name,distanceM:station.distanceM,
    start:data.start,end:stop.end,credit:data.credit,licence:data.licence,source:data.source,steps:[],comparisons:[]};
}

// Reuse the site balance for each cumulative depth, always starting with
// the same ground storage and tank space. Route only the chosen scenario.
function balanceAt(frame:Frame,event:EventInput,proposal?:Proposal,patch?:GroundChange) {
  return ({hour,end}:Rainfall["hours"][number],throughMm:number)=>{
    const input={...event,rainMm:throughMm};
    const existing=runEvent(frame,undefined,input)?.balance;
    const proposed=proposal || patch ? runEvent(frame,undefined,input,proposal,undefined,undefined,patch)?.balance : undefined;
    const added=proposal?.newCoverM2;
    return {hour,end,throughMm,grossL:frame.site.lotM2*throughMm,existingRunoffL:existing?.runoffL??null,
      proposedRunoffL:proposed?.runoffL??null,capturedL:proposed?.capturedL??null,
      overflowL:proposed && added!=null ? Math.max(0,added*throughMm-proposed.capturedL) : null};
  };
}

export function recordedSteps({data,hours}:Observation,frame:Frame,event:EventInput,proposal?:Proposal,patch?:GroundChange) {
  const calculate=balanceAt(frame,event,proposal,patch);
  return data.hours.slice(0,hours).map(h=>{
    if (h.throughMm==null || !h.rainRecord) throw Error("Incomplete rainfall series");
    return calculate(h,h.throughMm);
  });
}

export function compareGauges({data,hours}:Observation,frame:Frame,event:EventInput,proposal?:Proposal,
  patch?:GroundChange):RainInput["comparisons"] {
  const calculate=balanceAt(frame,event,proposal,patch);
  const at=data.hours[hours-1];
  return data.gauges.flatMap(({id,name,distanceM,cumulativeMm,day})=>{
    const amount=cumulativeMm[hours-1];
    if (day?.status!=="checked" || amount==null) return [];
    return [{gauge:id,name,distanceM,balance:calculate(at,amount)}];
  });
}

export function recordedRain(input:Observation,frame:Frame,event:EventInput,proposal?:Proposal,
  patch?:GroundChange): RainInput {
  return {...rainSource(input),steps:recordedSteps(input,frame,event,proposal,patch),
    comparisons:compareGauges(input,frame,event,proposal,patch)};
}
