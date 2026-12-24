"use client";

import { type ReactNode,useEffect,useRef,useState } from "react";
import type { Map as LeafletMap,LatLngBoundsExpression } from "leaflet";
import { LocateFixed } from "lucide-react";
import { Loading } from "./MapNotice";

export type L=typeof import("leaflet");
export type Frame={map:LeafletMap; L:L};
export type View={map:string; bounds:string};
export function box(b:number[]):LatLngBoundsExpression {
  return [[b[1],b[0]],[b[3],b[2]]];
}
export function fit(map:LeafletMap,bounds:number[],padding=28,maxZoom=18) {
  map.fitBounds(box(bounds),{padding:[padding,padding],maxZoom,animate:false});
}
function position(value:string|null) {
  if (!value) return;
  const [lat,lng,zoom]=value.split(",").map(Number);
  if (lat>=-55 && lat<=0 && lng>=95 && lng<=170 && zoom>=2 && zoom<=21) return {lat,lng,zoom};
}
const round=(n:number)=>Number(n.toFixed(6));
export function currentView(map:LeafletMap):View {
  const {lat,lng}=map.getCenter(),b=map.getBounds();
  return {map:[round(lat),round(lng),map.getZoom()].join(","),
    bounds:[Math.max(-180,b.getWest()),b.getSouth(),Math.min(180,b.getEast()),b.getNorth()].map(round).join(",")};
}

export function MapFrame({label,bounds,initial,changed,national=false,children,onReset}:{
  label:string;bounds:number[];initial:string|null;changed?:(v:View,initial?:boolean)=>void;national?:boolean;
  children:(f:Frame)=>ReactNode;onReset?:()=>void;
}) {
  const node=useRef<HTMLDivElement>(null);
  const [frame,setFrame]=useState<Frame>();
  const [failed,setFailed]=useState(false),[one,setOne]=useState(false);
  const start=useRef({bounds,initial});
  const update=useRef(changed);
  useEffect(()=>{update.current=changed;},[changed]);
  useEffect(()=>{
    const slot=node.current!;
    let closed=false;
    let map:LeafletMap|undefined,observer:ResizeObserver|undefined,rest:ReturnType<typeof setTimeout>|undefined;
    // On a touch screen one finger scrolls the page past the map, and two move and zoom it.
    const touch=matchMedia("(pointer:coarse)").matches;
    const swipe=({touches}:TouchEvent)=>{
      clearTimeout(rest);
      setOne(touches.length===1);
      rest=setTimeout(()=>setOne(false),1200);
    };
    if (touch) slot.addEventListener("touchmove",swipe,{passive:true});
    import("leaflet").then(L=>{
      if (closed) return;
      const instance=L.map(slot,{attributionControl:false,zoomControl:false,zoomSnap:.25,zoomDelta:1,
        zoomAnimation:false,fadeAnimation:false,preferCanvas:true, minZoom:national ? 2 : 3,maxZoom:national ? 16 : 21,
        maxBounds:[[-67,65],[18,193]],maxBoundsViscosity:.9,scrollWheelZoom:national,dragging:!touch,keyboard:true});
      map=instance;
      const v=position(start.current.initial);
      if (v) instance.setView([v.lat,v.lng],v.zoom,{animate:false});
      else fit(instance,start.current.bounds,national ? 24 : 32,national ? 11 : 16);
      L.control.zoom({position:"topright"}).addTo(instance);
      L.control.scale({imperial:false,position:"bottomleft",maxWidth:90}).addTo(instance);
      observer=new ResizeObserver(()=>instance.invalidateSize({pan:false,debounceMoveend:true}));
      observer.observe(slot);
      update.current?.(currentView(instance),true);
      instance.on("moveend",()=>update.current?.(currentView(instance)));
      setFrame({map:instance,L});
    }).catch(()=>{if (!closed) setFailed(true);});
    return ()=>{closed=true;clearTimeout(rest);slot.removeEventListener("touchmove",swipe);observer?.disconnect();map?.off();map?.remove();};
  },[national]);

  return <div className={"su-map"+(national?" su-national":"")}>
    <div className="su-surface" ref={node} role="region" aria-label={label}/>
    {failed ? <p className="su-map-warning">Map unavailable. Use the list to explore.</p> :
      frame ? <>
        {children(frame)}
        <p className="su-fingers" data-on={one} aria-hidden>Use two fingers to move the map</p>
        <button type="button" className="su-fit" title="Fit map" aria-label="Fit map" onClick={()=>{
          fit(frame.map,bounds,national?24:32,national?11:16);
          onReset?.();
        }}><LocateFixed size={17}/></button>
      </> : <Loading text="Opening map…"/>}
    <a className="su-credit" href="https://www.abs.gov.au/statistics/standards/australian-statistical-geography-standard-asgs/edition-3-july-2021-june-2026"
       target="_blank" rel="noreferrer">ABS · ASGS 2021 · CC BY 4.0</a>
  </div>;
}
