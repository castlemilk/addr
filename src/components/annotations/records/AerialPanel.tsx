"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import type { Geometry, Position } from "../../../lib/annotations/model";
import { bounds, rankedPhotos } from "../../../lib/explorer/plan";
import type { PropertyData } from "../../../lib/explorer/types";
import { localMercator } from "../../../lib/local-mercator";
import type { PropertyRecord, Reading } from "../../../lib/records/types";
import { heightField } from "../../../lib/records/studio";

type Shape={rings:Position[][];kind:Geometry["type"];label:string;colour:string};
const initial={zoom:1,x:0,y:0};
const zoomBy=(factor:number,zoom:number)=>Math.min(14,Math.max(.5,factor*zoom));

export default function AerialPanel({record,peer,field,geometry}:{
  record:PropertyRecord;peer?:PropertyRecord;field:Reading;geometry?:Geometry;
}) {
  const [photos,setPhotos]=useState<PropertyData["photos"]>();
  const [error,setError]=useState("");
  const [retry,setRetry]=useState(0);
  const [failed,fail]=useState<string[]>([]);
  const [hidden,hide]=useState<string[]>([]);
  const [loaded,setLoaded]=useState("");
  const [view,setView]=useState(initial);
  const svg=useRef<SVGSVGElement>(null);
  const drag=useRef<{x:number;y:number;id:number}|null>(null);
  const {address}=record;
  useEffect(()=>{
    const controller=new AbortController();
    const signal=AbortSignal.any([controller.signal,AbortSignal.timeout(30000)]);
    const params=new URLSearchParams({addressUuid:address.uuid,address:String(address.id),original:"1"});
    void fetch("/api/explore?"+params,{signal,cache:"no-store"}).then(async response=>{
      if (!response.ok) throw new Error();
      const data:PropertyData=await response.json();
      if (data.address.uuid!==address.uuid || data.address.lon!==address.lon || data.address.lat!==address.lat) throw new Error();
      if (!controller.signal.aborted) setPhotos(data.photos);
    }).catch(()=>{if (!controller.signal.aborted) setError("Aerial photos unavailable");});
    return ()=>controller.abort();
  },[address,retry]);
  const shapes=useMemo(()=>{
    const frame=localMercator(address);
    const result:Shape[]=[];
    function add(geo:Geometry|undefined,label:string,colour:string) {
      if (!geo) return;
      const raw=geo.type==="Polygon" ? geo.coordinates : geo.type==="Point" ? [[geo.coordinates]] : [geo.coordinates];
      const rings=raw.map(r=>r.map(([lon,lat])=>frame.project(lon,lat)));
      result.push({rings,kind:geo.type,label,colour});
    }
    const roof=heightField(record)?.geometry;
    if (field.key==="roof.height" && peer) add(heightField(peer)?.geometry,"Linked roof","#ffb85a");
    add(field.geometry ?? roof,field.geometry ? "Source" : "Roof","#96dfff");
    add(geometry,"Observation","#54f1be");
    return result;
  },[record,address,field,geometry,peer]);
  const points=useMemo(()=>shapes.length ? shapes.flatMap(s=>s.rings.flat()) : [[0,0] as Position],[shapes]);
  const box=bounds(points);
  const width=Math.max(20,box.width*1.3,box.height*1.65)/view.zoom;
  const cx=box.x+view.x,cy=box.y+view.y;
  const image=useMemo(()=>rankedPhotos(photos ?? [],points).find(p=>!failed.includes(p.sha)),[photos,points,failed]);
  const ready=image && image.sha===loaded;
  const zoom=(factor:number)=>setView(v=>({...v,zoom:zoomBy(factor,v.zoom)}));
  const status=error || (photos && !image ? failed.length ? "Image unavailable" : "No registered photo here" : "");
  return <>
    <div className="ps-scene">
      <svg ref={svg} style={{touchAction:view.zoom<=1 ? "pan-y" : "none"}} viewBox={[cx-width/2,-cy-width*.39,width,width*.78].join(" ")} tabIndex={0}
        role="img" aria-label="Aerial comparison. Drag or use arrow keys to pan. Plus and minus zoom. Home resets."
        onKeyDown={e=>{
          if (e.key==="Home") setView(initial);
          else if (e.key==="+" || e.key==="=" || e.key==="-") zoom(e.key==="-" ? .8 : 1.25);
          else if (e.key.startsWith("Arrow")) setView(v=>({...v,
            x:v.x+(e.key==="ArrowLeft" ? -1 : e.key==="ArrowRight" ? 1 : 0)*width*.08,
            y:v.y+(e.key==="ArrowUp" ? 1 : e.key==="ArrowDown" ? -1 : 0)*width*.08}));
          else return;
          e.preventDefault();
        }}
        onPointerDown={e=>{if (e.button!==0 || (e.pointerType==="touch" && view.zoom<=1)) return;drag.current={x:e.clientX,y:e.clientY,id:e.pointerId};e.currentTarget.setPointerCapture(e.pointerId);}}
        onLostPointerCapture={()=>{drag.current=null;}}
        onPointerMove={e=>{
          const start=drag.current,scale=svg.current?.getScreenCTM()?.a;
          if (!start || start.id!==e.pointerId || !scale) return;
          const dx=(e.clientX-start.x)/scale,dy=(e.clientY-start.y)/scale;
          drag.current={x:e.clientX,y:e.clientY,id:e.pointerId};
          setView(v=>({...v,x:v.x-dx,y:v.y+dy}));
        }}>
        <g transform="scale(1 -1)">
          {image && <image key={image.sha} href={"/api/scenes/image?"+new URLSearchParams({id:image.scene,version:image.sha})}
            width={image.width} height={image.height} preserveAspectRatio="none" opacity={.88}
            transform={"matrix("+image.pixelToMeters.flat().join(" ")+")"}
            onLoad={()=>setLoaded(image.sha)} onError={()=>fail(items=>[...items,image.sha])}/>}
          {shapes.filter(s=>!hidden.includes(s.label)).map(({rings,kind,label,colour})=><g key={label} stroke={colour}
            strokeWidth={2.4} fill={colour} fillOpacity={.09} strokeLinejoin="round" strokeLinecap="round">
            {kind==="Point" ? <circle cx={rings[0][0][0]} cy={rings[0][0][1]} r={width*.012} vectorEffect="non-scaling-stroke"/> :
              <path vectorEffect="non-scaling-stroke" fillRule="evenodd" strokeDasharray={label==="Linked roof" ? "6 5" : undefined}
                d={rings.map(r=>"M"+r.map(p=>p.join(",")).join("L")+(kind==="Polygon" ? "Z" : "")).join("")}/>}
          </g>)}
        </g>
      </svg>
      {!ready && <div className="ps-image-note" role="status">{status || "Loading aerial…"}
        {(error || failed.length>0 && !image) && <button onClick={()=>{setPhotos(undefined);fail([]);setError("");setRetry(n=>n+1);}}>Retry</button>}</div>}
      <div className="ps-view-tools">
        <button aria-label="Zoom in aerial" onClick={()=>zoom(1.35)}><Plus/></button>
        <button aria-label="Zoom out aerial" onClick={()=>zoom(1/1.35)}><Minus/></button>
        <button aria-label="Reset aerial view" onClick={()=>setView(initial)}><RotateCcw/></button>
      </div>
      {ready && <small className="ps-credit">{image.provider==="google" ? "Google" : image.provider}</small>}
    </div>
    <div className="ps-legend">{shapes.map(s=><button key={s.label} aria-pressed={!hidden.includes(s.label)}
      onClick={()=>hide(h=>h.includes(s.label) ? h.filter(k=>k!==s.label) : [...h,s.label])}>
      <i style={{borderColor:s.colour}}/>{s.label}</button>)}
      {!shapes.length && <span>No mapped position</span>}</div>
  </>;
}
