"use client";

import { useState,useSyncExternalStore } from "react";
import { Bookmark, BookmarkCheck } from "lucide-react";
import type { Review } from "@/lib/brief/model";
import { isSal } from "@/lib/suburbs/types";

export type SavedItem={id:string;label:string;kind:"address"|"suburb"|"street"|"search"|"site";query?:string;review?:Review};
export const isPlace=(item:SavedItem)=>item.kind==="address" || item.kind==="suburb" || item.kind==="street";
const key="addr:private:shortlist:1",changed="addr-shortlist";
let previous:string|undefined;
const empty:SavedItem[]=[];
let cached=empty;
const safeId=/^(?:vicmap-addr-\d+|[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})$/;
function valid(item:SavedItem) {
  if (!item || typeof item.label!=="string" || typeof item.id!=="string") return false;
  if (item.kind==="address") return safeId.test(item.id);
  if (item.kind==="suburb") return isSal(item.id);
  if (item.kind==="street") return item.id.length<=160 && /^[1-8]\d{4}:.+$/.test(item.id);
  return ["search","site"].includes(item.kind) && typeof item.query==="string";
}
const stored=()=>{try {return localStorage.getItem(key);} catch {return null;}};
/** Whether some of the saved text can't be shown here. Saving over it would lose that part for good. */
function damaged(value:string|null) {
  if (value===null) return false;
  try {
    const items=JSON.parse(value);
    return !Array.isArray(items) || !items.every(valid);
  } catch {return true;}
}
function read() {
  try {
    const value=localStorage.getItem(key)??"[]";
    if (value!==previous) {
      const items=JSON.parse(value);
      cached=Array.isArray(items) ? items.filter(valid).map((item:SavedItem)=>{
        const r=item.review;
        if (r && (!Number.isSafeInteger(r.at) || r.at<1 || r.at>8640000000000000 ||
          !r.versions || typeof r.versions!=="object" || Array.isArray(r.versions))) delete item.review;
        return item;
      }) : empty;
      previous=value;
    }
    return cached;
  } catch {return empty;}
}
function subscribe(callback:()=>void) {
  window.addEventListener("storage",callback);
  window.addEventListener(changed,callback);
  return ()=>{window.removeEventListener("storage",callback);window.removeEventListener(changed,callback);};
}
export function useShortlist() {
  const items=useSyncExternalStore(subscribe,read,()=>null);
  const [error,setError]=useState("");
  function write(next:SavedItem[]) {
    try {
      const last=localStorage.getItem(key);
      if (last!==null && damaged(last)) localStorage.setItem(key+":damaged:"+Date.now(),last);
      localStorage.setItem(key,JSON.stringify(next));
      window.dispatchEvent(new Event(changed));
      setError("");
    } catch {setError("This browser could not save your changes. Check local storage.");}
  }
  function toggle(item:SavedItem,versions?:Review["versions"]) {
    const all=read();
    const rest=all.filter(other=>other.id!==item.id);
    write(all.length===rest.length ? [versions ? {...item,review:{at:Date.now(),versions}} : item,...rest] : rest);
  }
  /** Puts back what `toggle` took out, where it was, with its review. */
  function restore(item:SavedItem,at:number) {
    const all=read();
    if (!all.some(other=>other.id===item.id)) write([...all.slice(0,at),item,...all.slice(at)]);
  }
  function review(id:string,versions:Review["versions"]) {
    const at=Date.now();
    write(read().map(item=>item.id===id ? {...item,review:{at,versions}} : item));
  }
  return {items:items??empty,ready:items!==null,toggle,restore,review,error,damaged:items!==null && damaged(stored())};
}

export function SaveButton({item,primary=false,short=false}:{item:SavedItem;primary?:boolean;/** Just "Save", where the place is named right above it. */short?:boolean}) {
  const {items,toggle,error}=useShortlist();
  const saved=items.some(v=>v.id===item.id);
  const label=item.kind==="address" ? "property" : isPlace(item) ? item.kind : "search";
  return <div className="su-save">
    <button className={"su-button"+(primary ? " su-primary" : "")} title="Saved only in this browser" aria-label={short && !saved ? "Save "+label : undefined} aria-pressed={saved} onClick={()=>toggle(item)}>
      {saved ? <BookmarkCheck size={16}/> : <Bookmark size={16}/>}{saved ? "Saved" : short ? "Save" : "Save "+label}
    </button>
    {error && <p role="alert">{error}</p>}
  </div>;
}
