import type { Field } from "./grid";
import { simulate } from "./simulate";
import { canopyTrial } from "./planting";
import type { Canopy, Grid, ScenarioReport, ScenarioSeries, Scenario, Settings, ShadeDuration, TreeSettings } from "./types";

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

export type StudyModel=Prepared & {retained?:Field;canopy?:Canopy};

export function withCanopy(source:Prepared,settings:TreeSettings):StudyModel {
  if (!source.field || source.unavailable || source.screenIssue) return source;
  return {...source,...canopyTrial(source.field,settings)};
}

export function evaluate(source:StudyModel,input:Settings):ScenarioReport {
  const {uuid,field,lowAhd,screenIssue}=source;
  const flood=input.scenario==="flood";
  const issue=source.unavailable ?? (!flood ? screenIssue : undefined);
  const result=issue || !field || lowAhd==null ? null : simulate(field,input,lowAhd);
  const canopy=!flood && source.canopy ? {...source.canopy} : undefined;
  if (canopy && result && !flood && input.trees && source.retained && lowAhd!=null) {
    const before=simulate(source.retained,input,lowAhd);
    if (result.scenario==="heat" && before?.scenario==="heat") {
      canopy.impact={retainedGrid:before.grid,retainedPercent:before.shadePercent,plantedPercent:result.shadePercent,
        newShadeM2:result.shadeM2-before.shadeM2};
    } else if (result.scenario==="wind" && before?.scenario==="wind") {
      canopy.impact={retainedGrid:before.grid,retainedPercent:before.openPercent,plantedPercent:result.openPercent,
        screenedPoints:Number((before.openPercent-result.openPercent).toFixed(2))};
    }
  }
  return {uuid,input,result,canopy,evidence:source.evidence,planning:flood ? source.planning : null,
    unavailable:result ? undefined : issue ?? "No open ground can be evaluated with these settings."};
}

export function maxRise(relief=5) {
  return Math.min(5,Math.max(.5,Math.ceil((relief+.05)*2)/2));
}

/** Isolate one variable at a time. A series reuses the same surface and
 * occluders as the map. It never fetches other addresses or fits a trend. */
export function comparison(source:StudyModel,mode:Scenario,season:"summer"|"winter"="summer",trees=true):
  {series:ScenarioSeries; duration?:ShadeDuration} {
  if (mode==="heat") {
    const hours=Array.from({length:10},(_,i)=>{
      const hour=8+i;
      const sample=(trees:boolean)=>evaluate(source,{scenario:mode,hour,season,trees});
      const {result:on,canopy}=sample(true),off=sample(false).result;
      return {hour,impact:canopy?.impact,on:on?.scenario==="heat" ? on : null,off:off?.scenario==="heat" ? off : null};
    });
    const points=hours.map(({hour:at,on,off,impact})=>({at,retained:impact?.retainedPercent,percent:(trees ? on : off)?.shadePercent??null,
      withTrees:on?.shadePercent,withoutTrees:off?.shadePercent}));
    const series:ScenarioSeries={axis:"hour",measure:"shadePercent",points};
    const pairs=hours.flatMap(({on,off,impact})=>on && off ? [{on:on.grid,off:off.grid,before:impact?.retainedGrid}] : []);
    return {series,duration:pairs.length===hours.length ? daylight(pairs,trees) : undefined};
  }
  if (mode==="wind") {
    const points=Array.from({length:8},(_,i)=>{
      const at=i*45;
      const sample=(trees:boolean)=>evaluate(source,{scenario:mode,bearing:at,trees});
      const {result:on,canopy}=sample(true),off=sample(false).result;
      const withTrees=on?.scenario==="wind" ? on.openPercent : undefined;
      const withoutTrees=off?.scenario==="wind" ? off.openPercent : undefined;
      return {at,withTrees,withoutTrees,retained:canopy?.impact?.retainedPercent,percent:(trees ? withTrees : withoutTrees)??null};
    });
    return {series:{axis:"bearing",measure:"openPercent",points}};
  }
  const top=maxRise(source.relief), step=top>2 ? .05 : .01;
  return {series:{axis:"rise",measure:"wetPercent",points:Array.from({length:9},(_,i)=>{
    const rise=Number((Math.round(top*i/8/step)*step).toFixed(2));
    const {result}=evaluate(source,{scenario:mode,rise});
    return {at:rise,percent:result?.scenario==="flood" ? result.wetPercent : null};
  })}};
}

export function compareSettings(source:Prepared,mode:Scenario,season?:"summer"|"winter",trees=true) {
  return comparison(source,mode,season,trees).series;
}

// Integrate binary sun visibility over nine hours. Count a crown only where
// the same centre is sunlit with the buildings and terrain still in place.
function daylight(pairs:{on:Grid;off:Grid;before?:Grid}[],trees:boolean):ShadeDuration|undefined {
  const grid=pairs[0].on;
  const added:Grid["values"]=grid.values.map(v=>v===null ? null : 0);
  const sun=added.slice();
  const gain=pairs.every(pair=>pair.before) ? added.slice() : undefined;
  for (const [k,{on,off,before}] of pairs.entries()) {
    const weight=k===0 || k===pairs.length-1 ? .5 : 1;
    for (let i=0;i<added.length;i++) {
      const a=on.values[i],b=off.values[i];
      if ((a==null)!==(added[i]==null) || (b==null)!==(added[i]==null)) return;
      if (a==null || b==null) continue;
      if (gain && before) {
        const current=before.values[i];
        if (current==null) return;
        if (a===0 && current>0) gain[i]=gain[i]!+weight;
      }
      if (a===0 && b>0) added[i]=added[i]!+weight;
      if ((trees ? a : b)>0) sun[i]=sun[i]!+weight;
    }
  }
  const mean=(values:Grid["values"])=>{
    const measured=values.filter(v=>v!=null);
    return Number((measured.reduce((a,b)=>a+b,0)/measured.length).toFixed(2));
  };
  return {addedShade:{...grid,unit:"h",values:added},directSun:{...grid,unit:"h",values:sun},
    meanAddedHours:mean(added),meanSunHours:mean(sun),
    threeHourM2:added.filter(v=>v!=null && v>=3).length*grid.step**2,
    ...(gain && {newShade:{...grid,unit:"h" as const,values:gain},meanNewHours:mean(gain),
      oneHourNewM2:gain.filter(v=>v!=null && v>=1).length*grid.step**2}),
    note:"Hourly samples from 08:00 to 17:00 Melbourne time, half weight at each end. Added shade compares opaque crowns with no crowns. Direct sun uses the selected tree setting."+
      (gain ? " New shade counts only the extra time from the proposed trees over the existing crowns." : "")};
}
