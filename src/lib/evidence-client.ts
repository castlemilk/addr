import { useEffect, useState } from "react";

export class EvidenceRequestError extends Error {
  constructor(message:string,readonly status:number) { super(message); }
}

export async function requestEvidence<T>(url:string,signal:AbortSignal):Promise<T> {
  const r=await fetch(url,{signal,cache:"no-store",headers:{Accept:"application/json"}});
  const type=r.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase();
  const data=type==="application/json" || type==="application/geo+json" ? await r.json() : null;
  // The service names a bad value by its field in the API, which means nothing on a page.
  const message=/^(?:validation errors?:|invalid parameter )/.test(data?.message) ? "This link has a value addr can’t use. Change that filter, or start again." : data?.message;
  if (!r.ok || !data) throw new EvidenceRequestError((r.status<500 && message) || "Property data is unavailable. Check the local service and try again.",r.status);
  return data;
}

/** Never paint the previous property's evidence under the newly selected address. */
export function useEvidence<T>(url:string|undefined,read=requestEvidence<T>,cache?:{
  pinnedUrl:(url:string,data:T)=>string; preview:(data:T)=>boolean;
}) {
  const [attempt,retry]=useState(0);
  const [state,setState]=useState<{url:string;attempt:number;data?:T;error?:string;status?:number}>();
  // The first successful response can also identify its exact versioned URL.
  // Selecting a sample then needs no duplicate request for the same dataset.
  const pinned=!!(url && state?.data && cache?.pinnedUrl(state.url,state.data)===url);
  const current=(state?.url===url || pinned) && state?.attempt===attempt ? state : null;
  // A layer can be disabled and re-enabled without changing its snapshot.
  // Reuse only an exact, successful request for a pinned release.
  const reusable=!!current?.data && (pinned || !!url?.includes("snapshot="));
  useEffect(()=>{
    if (!url || reusable) return;
    const controller=new AbortController();
    const {signal}=controller;
    read(url,signal).then(data=>{
      if (!signal.aborted) setState({url,attempt,data});
    }).catch(error=>{
      if (!signal.aborted) setState({url,attempt,
        status:error instanceof EvidenceRequestError ? error.status : undefined,
        error:error instanceof Error ? error.message : "Could not read the property."});
    });
    return ()=>controller.abort();
  },[url,attempt,reusable,read]);
  const pending=!!url && !current;
  const preview=pending && state?.data && cache?.preview(state.data) ? state.data : undefined;
  return {data:current?.data,preview,error:current?.error,status:current?.status,pending,retry:()=>retry(i=>i+1)};
}
