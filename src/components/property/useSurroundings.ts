import { useCallback, useMemo, useState } from "react";
import { changeQuery } from "@/lib/explorer/display";
import type { SitePinCheck } from "@/lib/pin-check";
import { propertyPath } from "@/lib/property-links";
import { completeLayer, useEvidence } from "@/lib/sites/client";
import type { ContextSummary } from "@/lib/surroundings";
import {
  activeGroups, contextItem, contextKey, contextParams, contextView, groups, groupOf, matchesContext,
  type PinFilter, type PinScope, type SurroundingsMap, type VicmapGroup,
} from "@/lib/surroundings-view";

type Request={enabled:VicmapGroup[];key?:string;version?:string;filter?:PinFilter;fit?:boolean};
const load=(url:string,signal:AbortSignal)=>completeLayer<SurroundingsMap>(url,signal,r=>r.surroundings?.version);

function fromQuery(params:Pick<URLSearchParams,"get">,restore:boolean,defaultOn=false):Request {
  const enabled=activeGroups(params.get("surroundings") ?? (defaultOn ? "all" : null));
  if(!restore || !enabled.length)return {enabled};
  const key=params.get("vicmapFeature") || undefined;
  const scope=params.get("vicmapScope");
  const version=params.get("vicmapVersion") || "";
  const peer=params.get("vicmapPeer") || "";
  return {enabled,key,version,fit:!!key || !!scope,filter:scope===null ? undefined : {scope,peer,version}};
}

export function useSurroundings(uuid?:string,summary?:ContextSummary,check?:SitePinCheck,
  plan?:Pick<URLSearchParams,"get">) {
  const [mapRequest,setRequest]=useState<Request>({enabled:[]});
  const request=useMemo(()=>plan && summary ? fromQuery(plan,true,true) : mapRequest,[plan,summary,mapRequest]);
  const restoreContext=useCallback((params:URLSearchParams,restore:boolean)=>{
    setRequest(fromQuery(params,restore));
  },[]);
  const {enabled,filter}=request;
  const url=enabled.length && uuid && summary ? propertyPath("layer",uuid,"surroundings")+"?limit=100" : undefined;
  const {data,pending,error,retry}=useEvidence(url,load);
  const stale=!!(data && (!summary || !uuid || !matchesContext(data,uuid,summary)));
  const current=stale ? undefined : data;
  const view=useMemo(()=>current && contextView(current,enabled,check,filter),[current,enabled,check,filter]);
  const {collection,parts}=view ?? {};
  const visible=collection?.features;
  const found=request.version && request.version!==summary?.version ? undefined :
    visible?.find(f=>contextKey(contextItem(f))===request.key);
  const selected=found && contextItem(found);
  const missing=!!(view && request.key && !selected);
  const scopeUnavailable=!!(current && filter && !view);
  const params=contextParams(enabled,selected,summary?.version,filter);
  const area=filter?.scope==="shared" ? "Shared" : filter?.scope==="vicmapOnly" ? "Vicmap only" : "Local only";
  const unavailable=!!enabled.length && !pending && !scopeUnavailable && !visible;
  const caption=!enabled.length ? "" : pending ? "Loading parcels and roads…" :
    scopeUnavailable ? "Pin comparison unavailable" : !visible ? "Parcels and roads unavailable" :
    missing ? "Selected record unavailable" : (filter ? area+", " : "")+visible.length+(visible.length===1 ? " record" : " records");

  const choose=useCallback((next:VicmapGroup[],item?:typeof selected,fit=false,subset?:PinFilter)=>{
    const nextParams=contextParams(next,item,summary?.version,subset);
    if(!plan)setRequest({enabled:next,key:nextParams.vicmapFeature,version:nextParams.vicmapVersion,filter:subset,fit});
    changeQuery({surroundings:nextParams.surroundings ?? (plan ? "none" : null),
      vicmapFeature:nextParams.vicmapFeature ?? null,vicmapVersion:nextParams.vicmapVersion ?? null,
      vicmapScope:nextParams.vicmapScope ?? null,vicmapPeer:nextParams.vicmapPeer ?? null},true);
  },[plan,summary]);
  const toggle=(group:VicmapGroup)=>{
    const next=groups.filter(g=>g===group ? !enabled.includes(g) : enabled.includes(g));
    const keep=selected && next.some(g=>g===groupOf(selected));
    choose(next,keep ? selected : undefined,false,next.length ? filter : undefined);
  };
  const setScope=(scope?:PinScope)=>{
    if(scope && (!parts || !summary))return;
    const subset=scope && parts && summary ? {scope,peer:parts.address.uuid,version:summary.version} : undefined;
    const matches=scope && parts?.[scope==="shared" ? "shared" : "unique"];
    const item=!matches ? selected : matches.length===1 ? contextItem(matches[0]) :
      matches.some(f=>contextItem(f)===selected) ? selected : undefined;
    choose(enabled,item,!!scope,subset);
  };
  const select=(key?:string,fit=false)=>{
    const feature=key && visible?.find(f=>contextKey(contextItem(f))===key);
    choose(enabled,feature ? contextItem(feature) : undefined,fit,filter);
  };
  const showAll=()=>choose([...groups]);
  const clear=()=>choose([]);
  return {request,restoreContext,params,enabled,summary,current,collection,visible,selected,pending,error,retry,
    caption,unavailable,parts,scope:filter?.scope,scopeUnavailable,setScope,stale,missing,toggle,select,showAll,clear};
}
export type SurroundingsControl=ReturnType<typeof useSurroundings>;
