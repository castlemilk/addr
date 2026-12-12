import type { Field } from "./grid";
import { simulate } from "./simulate";
import type { ScenarioReport, ScenarioSeries, Scenario, Settings } from "./types";

export type Prepared=Pick<ScenarioReport,"uuid"|"evidence"|"planning"> & {
  lowAhd?:number; relief?:number; field?:Field; unavailable?:string; screenIssue?:string;
};

/** Send the varying model inputs only on entry to the interactive view. No
 * camera metadata, scan IDs or proposed edits are needed to re-run a slider. */
export function pack({field,...source}:Prepared) {
  if (!field) return {...source,field:null};
  const {ground,roofs,foliage,...layout}=field;
  return {...source,field:{...layout,ground:Array.from(ground),foliage:Array.from(foliage),
    roofs:Array.from(roofs).flatMap((z,i)=>Number.isFinite(z) ? [[i,z] as const] : [])}};
}
export type Packet=ReturnType<typeof pack>;

export function unpack({field,...source}:Packet):Prepared {
  if (!field) return source;
  const roofs=new Float64Array(field.ground.length).fill(-Infinity);
  for (const [i,z] of field.roofs) roofs[i]=z;
  return {...source,field:{...field,ground:Float64Array.from(field.ground),foliage:new Map(field.foliage),roofs}};
}

export function evaluate(source:Prepared,input:Settings):ScenarioReport {
  const {uuid,field,lowAhd,screenIssue}=source;
  const flood=input.scenario==="flood";
  const issue=source.unavailable ?? (!flood ? screenIssue : undefined);
  const result=issue || !field || lowAhd==null ? null : simulate(field,input,lowAhd);
  return {uuid,input,result,evidence:source.evidence,planning:flood ? source.planning : null,
    unavailable:result ? undefined : issue ?? "No open ground can be evaluated with these settings."};
}

export function maxRise(relief=5) {
  return Math.min(5,Math.max(.5,Math.ceil((relief+.05)*2)/2));
}

/** Isolate one variable at a time. A series reuses the same surface and
 * occluders as the map. It never fetches other addresses or fits a trend. */
export function compareSettings(source:Prepared,mode:Scenario,season:"summer"|"winter"="summer",trees=true):ScenarioSeries {
  const point=(at:number,input:Settings)=>{
    const {result}=evaluate(source,input);
    const percent=!result ? null : result.scenario==="heat" ? result.shadePercent :
      result.scenario==="wind" ? result.openPercent : result.wetPercent;
    return {at,percent};
  };
  if (mode==="heat") return {axis:"hour",measure:"shadePercent",
    points:Array.from({length:10},(_,i)=>point(i+8,{scenario:mode,hour:i+8,season,trees}))};
  if (mode==="wind") return {axis:"bearing",measure:"openPercent",
    points:Array.from({length:8},(_,i)=>point(i*45,{scenario:mode,bearing:i*45,trees}))};
  const top=maxRise(source.relief), step=top>2 ? .05 : .01;
  return {axis:"rise",measure:"wetPercent",points:Array.from({length:9},(_,i)=>{
    const rise=Number((Math.round(top*i/8/step)*step).toFixed(2));
    return point(rise,{scenario:mode,rise});
  })};
}
