import type { DatabaseSync } from "node:sqlite";
import { publicMode } from "../../src/lib/public/mode";
import { held } from "../public/people";
import { batch, check } from "./normalize";
import type { Channel } from "./sources";
import { previous, store } from "./storage";

const maximumBytes=4*1024*1024;
async function bytes(response:Response) {
  if (response.status!==200) {
    await response.body?.cancel();
    throw new Error("HTTP "+response.status);
  }
  check(Number(response.headers.get("content-length"))<=maximumBytes && response.body,"Missing or oversized feed");
  const reader=response.body.getReader();
  const chunks:Uint8Array[]=[];
  let size=0;
  try {
    for (;;) {
      const {done,value}=await reader.read();
      if (done) break;
      size+=value.length;
      check(size<=maximumBytes,"Oversized feed");
      chunks.push(value);
    }
  } finally { await reader.cancel(); }
  check(size>0,"Empty feed");
  return Buffer.concat(chunks);
}

async function content(response:Response) {
  return new TextDecoder("utf-8",{fatal:true}).decode(await bytes(response));
}

export async function refresh(db:DatabaseSync,channel:Channel,due=false,request=fetch) {
  const {source,feed,minutes}=channel;
  // Consumer Affairs Victoria requests visits between 03:00 and 08:45 UTC.
  const utc=new Date();
  if (feed?.startsWith("https://www.consumer.vic.gov.au/") &&
    (utc.getUTCHours()<3 || utc.getUTCHours()*60+utc.getUTCMinutes()>=525)) return {outsideVisitHours:true};
  const prior=previous(db,source);
  if (due && prior.success && Date.now()-prior.success<minutes*60_000) return {deferred:true};
  try {
    let body="",etag,modified;
    const headers=new Headers({"User-Agent":"addr-updates/1.0 (public feed reader)"});
    const get=(url:string)=>request(url,{headers,redirect:"error",signal:AbortSignal.timeout(20_000)});
    if (feed) {
      // A deadline can change on a detail page while the listing stays the same.
      const conditional=!channel.release && !channel.readsDetails;
      if (conditional && prior.etag) headers.set("If-None-Match",prior.etag);
      if (conditional && prior.modified) headers.set("If-Modified-Since",prior.modified);
      const response=await get(feed);
      if (response.status===304 && conditional && (prior.etag || prior.modified)) {
        return store(db,source,prior,{unchanged:true});
      }
      etag=response.headers.get("etag")??undefined;
      modified=response.headers.get("last-modified")??undefined;
      body=await content(response);
    }
    // A release page and its statistical series can change independently.
    // Verify both every time and commit only when their periods agree.
    let parsed;
    if (channel.release) {
      const dataset=channel.release(body);
      if ("redirect" in dataset) {
        // The catalogue links to a stable DFFH alias. Allow just its one
        // checked hop to a workbook on the same host.
        let file=await request(dataset.url,{headers,redirect:"manual",signal:AbortSignal.timeout(20_000)});
        if ([301,302,307,308].includes(file.status)) {
          await file.body?.cancel();
          file=await get(dataset.redirect(file.headers.get("location")??""));
        }
        parsed=dataset.read(await bytes(file));
      } else parsed=dataset.read(await content(await get(dataset.url)));
    } else {
      let pages=0;
      parsed=await channel.parse(body,async url=>{
        const page=new URL(url);
        check(feed && page.origin===new URL(feed).origin && !page.search && !page.hash && ++pages<=8,
          "Unexpected project page");
        return content(await get(url));
      });
    }
    const {items,skipped}=parsed;
    const rows=batch(source,items).filter(({update})=>!publicMode() || !held(source.id,update));
    const counts=store(db,source,prior,{rows,skipped,etag,modified});
    return {...counts,skipped};
  } catch (error) {
    // Keep private diagnostics out of the public read model. Store only an
    // error category, never a response body, input record or network URL.
    const message=error instanceof Error ? error.message : "Read failed";
    const failure=/^HTTP \d{3}$/.test(message) ? message : "Refresh failed";
    store(db,source,prior,{failure});
    throw error;
  }
}
