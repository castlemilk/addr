import { useEffect, useMemo, useState } from "react";
import { loadOffsets, type OffsetTools } from "@/lib/design/offsets";
import { checkSketch, planArea } from "@/lib/design/planning";
import type { Frame, XY } from "@/lib/design/geometry";
import type { Planning, Setbacks } from "@/lib/design/types";

export const noSetbacks:Setbacks = {setbackM:0,streetSetbackM:0,avoidCodes:[]};

// A failed module download must leave the site, source evidence and draft usable.
export function usePlanning(frame:Frame, evidence:Planning, settings:Setbacks, points:XY[], active:boolean) {
  const [attempt,retry] = useState(0);
  const [state,setState] = useState<Partial<OffsetTools>&{error?:string}>({});
  const needed = active || settings!==noSetbacks;
  useEffect(()=>{
    if (!needed || state.calculate) return;
    let current = true;
    loadOffsets().then(tools=>{
      if (current) setState(tools);
    }).catch(()=>{
      if (current) setState({error:"Setback tools could not load. Your sketch is still available."});
    });
    return ()=>{ current=false; };
  },[attempt,needed,state.calculate]);

  const {area,error} = useMemo(()=>{
    if (state.calculate && settings!==noSetbacks) {
      try { return {area:planArea(frame,evidence,settings,state.calculate)}; }
      catch { return {area:planArea(frame,evidence,noSetbacks),error:"Unable to resolve this outline. Change a distance or reset the settings."}; }
    }
    return {area:planArea(frame,evidence,noSetbacks),error:state.error};
  },[frame,evidence,settings,state]);
  const {planning,envelope} = useMemo(()=>checkSketch(frame,evidence,area,points),[frame,evidence,area,points]);
  return {
    area, planning, envelope, error, calculate:state.calculate, fit:state.fit, ready:!!state.calculate, measured:settings===noSetbacks || area.changed,
    retry:()=>{setState({});retry(n=>n+1);},
  };
}
export type PlanningResult = ReturnType<typeof usePlanning>;
