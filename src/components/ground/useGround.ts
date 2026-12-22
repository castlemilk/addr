import { useCallback, useMemo, useState } from "react";
import { changeQuery } from "@/lib/explorer/display";
import { requestEvidence, useEvidence } from "@/lib/sites/client";
import type { SectionReport } from "@/lib/ground/types";
import {
  enabled, entryTotals, groundBounds, groundChanges, groundFeatures, groundOptions, groundQuery, groundUrl, preferredSample, type GroundOptions,
} from "@/lib/ground/view";

function pin(url:string,data:SectionReport) {
  return url.includes("&version=") ? url : url+"&version="+data.version;
}

export type GroundControl=ReturnType<typeof useGround>;

export function useGround(uuid:string|undefined,options:GroundOptions,save:(o:GroundOptions)=>void,terrain?:string) {
  const active=enabled(options);
  const url=uuid && active ? groundUrl(uuid,options) : undefined;
  const result=useEvidence(url,requestEvidence<SectionReport>,{
    pinnedUrl:pin,
    // Keep the controls mounted during adjustments on this exact release only.
    preview:prior=>prior.uuid===uuid && prior.version===options.groundVersion && prior.elevationVersion===terrain,
  });
  const mismatch=result.data && (result.data.uuid!==uuid ||
    (terrain!=null && result.data.elevationVersion!==terrain) ||
    (options.groundVersion!=null && result.data.version!==options.groundVersion));
  const data=mismatch ? undefined : result.data ?? result.preview;
  const error=mismatch ? "The address or elevation data changed. Reload this property." : result.error;
  const path=data?.section;
  const sample=path ? preferredSample(path,options.groundSample) : 0;
  const entries=data?.runoff?.entries ?? [];
  const entry=entries.find(p=>p.id===options.entry) ?? entries[0];
  const {section,runoff}=options;
  const features=useMemo(()=>data && groundFeatures(data,{section,runoff}),[data,section,runoff]);
  const bounds=useMemo(()=>features && groundBounds(features),[features]);
  const selection={...options,groundVersion:data?.version ?? options.groundVersion};
  const set=(changes:Partial<GroundOptions>)=>{
    const next={...selection,...changes};
    if("frontage" in changes || "alongPercent" in changes)delete next.groundSample;
    if("marginM" in changes)delete next.entry;
    if(!next.runoff || !next.upstream)delete next.upstream;
    save(enabled(next) ? next : {section:false,runoff:false});
  };
  const reset=()=>save({section,runoff});
  return {options,active,data,pending:result.pending,error,retry:result.retry,set,reset,selection,
    sample,entry,features,bounds,query:groundQuery(options,data)};
}

// A map lookup keeps enabled layers but discards the previous property's
// frontage, release, sample and path. A deep link restores the full selection.
export function useMapGround(uuid?:string,terrain?:string) {
  const [options,store]=useState<GroundOptions>({section:false,runoff:false});
  const save=(o:GroundOptions)=>{
    store(o);
    changeQuery(groundChanges(o),true);
  };
  const restoreGround=useCallback((p:URLSearchParams,restore:boolean)=>{
    store(groundOptions(p,restore));
  },[]);
  const control=useGround(uuid,options,save,terrain);
  const params:Record<string,string>={};
  for(const [k,v] of Object.entries(groundChanges(control.selection)))if(v!=null)params[k]=v;
  return {...control,restoreGround,params};
}

export type MapGround=ReturnType<typeof useMapGround>;

export function foldedGround(control?:MapGround) {
  if(!control?.active)return "";
  const {data,options,sample,entry}=control;
  if(control.pending)return "Reading ground…";
  if(!data)return "Ground unavailable";
  const z=options.section ? data.section?.samples[sample]?.groundAhd : undefined;
  return [options.section && (z!=null ? z.toFixed(1)+" m AHD" : "Section unavailable"),
    options.runoff && (entry && data.runoff ? entryTotals(entry,data.runoff).litres.toLocaleString("en-AU",{maximumFractionDigits:1})+" L at entry" :
      data.runoff ? "No entry" : "Runoff unavailable")].filter(Boolean).join(" · ");
}
