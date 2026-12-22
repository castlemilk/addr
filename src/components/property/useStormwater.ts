import { useCallback, useMemo, useState } from "react";
import { changeQuery } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { completeLayer, useEvidence } from "@/lib/sites/client";
import type { CityDrains } from "@/lib/stormwater";
import {
  drainKind, drainSelection, filterDrains, matchesDrains, recordOf,
  type DrainMap, type DrainMode, type DrainSelection,
} from "@/lib/stormwater-view";

const load=(url:string,signal:AbortSignal)=>completeLayer<DrainMap>(url,signal,r=>r.stormwater?.version);

export function useDrainRecords(uuid?:string,summary?:CityDrains) {
  const url=uuid && summary ? propertyPath("layer",uuid,"stormwater")+"?limit=100" : undefined;
  const {data,pending,error,retry}=useEvidence(url,load);
  const stale=!!(data && (!summary || !uuid || !matchesDrains(data,uuid,summary)));
  return {current:stale ? undefined : data,stale,pending,error,retry};
}

export function useStormwater(uuid?:string,summary?:CityDrains) {
  const [request,setRequest]=useState<DrainSelection>();
  const restoreDrains=useCallback((params:URLSearchParams,restore:boolean)=>{
    setRequest(drainSelection(params,restore));
  },[]);
  const choose=useCallback((next?:DrainSelection)=>{
    setRequest(next);
    changeQuery({stormwater:next?.mode ?? null,drain:next?.key ?? null,drainVersion:next?.key ? summary?.version ?? null : null},true);
  },[summary?.version]);
  const mode=request?.mode;
  const {current,stale,pending,error,retry}=useDrainRecords(mode && uuid,summary);
  const visible=useMemo(()=>current && mode ? filterDrains(current.features,mode) : undefined,[current,mode]);
  const linked=request?.version && request.version!==summary?.version ? undefined :
    visible?.find(f=>recordOf(f).key===request?.key);
  const missing=!!(request?.key && visible && !linked);
  const selected=linked && recordOf(linked);
  const select=useCallback((key?:string)=>{
    if(mode)choose({mode,key,view:key ? "record" : undefined});
  },[mode,choose]);
  const toggle=(kind:"pits"|"pipes")=>{
    const next:DrainMode|undefined=mode==="both" ? (kind==="pits" ? "pipes" : "pits") :
      mode===kind ? undefined : mode ? "both" : kind;
    const key=selected && (next==="both" || next===drainKind(selected)) ? selected.key : undefined;
    choose(next ? {mode:next,key,view:mode ? undefined : "fit"} : undefined);
  };
  const fit=()=>{if(mode)choose({mode,view:"fit"});};
  return {request,summary,restoreDrains,mode,current,stale,pending,error,retry,visible,selected,missing,choose,toggle,select,fit};
}
export type DrainControl=ReturnType<typeof useStormwater>;
