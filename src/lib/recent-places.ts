"use client";

import { useEffect,useSyncExternalStore } from "react";

// The last places someone opened, so the search box can offer the way back. They stay in this browser, and nothing sends them anywhere.
export type RecentPlace={kind:"address"|"home"|"suburb"|"council";id:string;title:string;detail:string;path:string};
const key="addr:private:recent:1",changed="addr-recent",KEEP=8;
const pages={address:/^\/(?:reports\/|map\?)/,home:/^\/homes\//,suburb:/^\/suburbs\//,council:/^\/council\//};
const empty:RecentPlace[]=[];
let previous:string|null=null,cached=empty;

const valid=(item:RecentPlace)=>!!item && Object.hasOwn(pages,item.kind) && [item.id,item.title,item.detail,item.path].every(text=>typeof text==="string" && text.length<=600) &&
  !!item.title && pages[item.kind].test(item.path);
function read() {
  try {
    const value=localStorage.getItem(key);
    if (value!==previous) {
      const items=JSON.parse(value ?? "[]");
      cached=Array.isArray(items) ? items.filter(valid).slice(0,KEEP) : empty;
      previous=value;
    }
    return cached;
  } catch {return empty;}
}
function write(items:RecentPlace[]) {
  // A browser that keeps nothing still opens every page.
  try {
    if (items.length) localStorage.setItem(key,JSON.stringify(items));
    else localStorage.removeItem(key);
    window.dispatchEvent(new Event(changed));
  } catch {}
}
function subscribe(callback:()=>void) {
  window.addEventListener("storage",callback);
  window.addEventListener(changed,callback);
  return ()=>{window.removeEventListener("storage",callback);window.removeEventListener(changed,callback);};
}
const same=(a:RecentPlace,b:RecentPlace)=>a.kind===b.kind && a.id===b.id;

/** Puts a place at the top of the list. One place stands there once, with the page it was last open on. */
export function remember(item:RecentPlace) {
  if (!valid(item)) return;
  const [first]=read();
  if (first && same(first,item) && first.path===item.path && first.title===item.title) return;
  write([item,...read().filter(other=>!same(other,item))].slice(0,KEEP));
}
/** For a page about one place: it goes on the list once the page knows what it is showing. */
export function useVisit(item:RecentPlace|undefined) {
  const text=item && JSON.stringify(item);
  useEffect(()=>{ if (text) remember(JSON.parse(text)); },[text]);
}
export const forgetRecent=()=>write([]);
export const useRecent=()=>useSyncExternalStore(subscribe,read,()=>empty);
