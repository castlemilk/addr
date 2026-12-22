import { useEffect, useRef } from "react";
import type { LayerSpecification, Map as PropertyMap, MapMouseEvent } from "maplibre-gl";
import type { Position } from "geojson";
import { nearestOnSegment } from "@/lib/segment";
import { directionArrows, entryTotals, lonLat } from "@/lib/ground/view";
import { usePropertyMapLayer } from "../property/usePropertyMapLayer";
import type { GroundControl } from "./useGround";

const source="property-ground-section";
const layers:LayerSpecification[]=[
  {id:"section-surfaces",source,type:"fill",filter:["in","kind","strip","path","crossing","building"],paint:{
    "fill-color":["match",["get","kind"],"strip","#40bd85","path","#9585c6","crossing","#e78b47","#90abc1"],
    "fill-opacity":.28}},
  {id:"section-context",source,type:"line",filter:["in","kind","front","trail","road","building"],paint:{
    "line-color":["match",["get","kind"],"front","#007966","trail","#855125","road","#415461","#49667e"],
    "line-width":1.7,"line-dasharray":[4,2]}},
  {id:"ground-contributors",source,type:"fill",filter:["in","kind","source","upstream"],
    paint:{"fill-color":["match",["get","kind"],"upstream","#10cb86","#31aaff"],"fill-opacity":.38}},
  {id:"ground-branches",source,type:"line",filter:["==","kind","route"],
    paint:{"line-color":"#0684e1","line-opacity":.86,"line-width":2}},
  {id:"ground-cutoffs",source,type:"line",filter:["==","kind","cutoff"],
    paint:{"line-color":"#c34c00","line-width":4}},
  {id:"ground-entries",source,type:"circle",filter:["==","kind","entry"],
    paint:{"circle-color":"#0072cd","circle-radius":3.5,"circle-stroke-width":1.2,"circle-stroke-color":"white"}},
];
type XY=[number,number];
const project=(map:PropertyMap,[x,y]:Position):XY=> {
  const p=map.project([x,y]);
  return [p.x,p.y];
};

// Measure in screen pixels, including pitch, bearing and DEM height. A roof may
// obscure the ground below it. The annotated line is still selectable there.
export function pickGround(map:PropertyMap,event:MapMouseEvent,control?:GroundControl) {
  if(!control?.data)return false;
  const {options,data,set}=control;
  const click:XY=[event.point.x,event.point.y];
  const dist=([x,y]:XY)=>Math.hypot(x-click[0],y-click[1]);
  let best=9,hit:undefined|{groundSample:number}|{entry:number};
  const inspect=(coords:Position[],id?:number)=>{
    let a=project(map,coords[0]);
    for(let i=1;i<coords.length;i++) {
      const b=project(map,coords[i]);
      const d=dist(nearestOnSegment(click,a,b));
      if(d<best) {
        best=d;
        hit=id!=null ? {entry:id} : {groundSample:dist(a)<dist(b) ? i-1 : i};
      }
      a=b;
    }
  };
  if(options.section && data.section)inspect(data.section.samples.map(lonLat));
  if(options.runoff && data.runoff) {
    for(const e of data.runoff.entries)if(e.trace)inspect(e.trace.coordinates,e.id);
    if(!hit && map.getLayer("ground-contributors")) {
      const id=map.queryRenderedFeatures(event.point,{layers:["ground-contributors"]})[0]?.properties?.id;
      if(data.runoff.entries.some(e=>e.id===id))hit={entry:id};
    }
  }
  if(!hit)return false;
  set(hit);
  return true;
}

// These are annotations above the 3D scene, like a survey marker. Project
// every vertex again when the camera or terrain tiles change, including
// samples hidden beneath roofs. Never lift or edit the underlying model.
export default function GroundLayer({map,control}:{map:PropertyMap|null;control?:GroundControl}) {
  const svg=useRef<SVGSVGElement>(null);
  const features=control?.features;
  const section=control?.options.section ? control.data?.section : undefined;
  const sample=section && control && section.samples[control.sample];
  const entry=control?.options.runoff ? control.entry : undefined;
  const index=entry && control?.data?.runoff?.entries.findIndex(e=>e.id===entry.id);
  usePropertyMapLayer(map,features,source,layers,"Vicmap © State of Victoria · CC BY 4.0","over");
  useEffect(()=>{
    const root=svg.current;
    if(!map || !root)return;
    const annotation=(kind:string,line:Position[],dot:Position,dy:number)=>{
      const group=root.querySelector<SVGGElement>("[data-line='"+kind+"']")!;
      const paths=group.querySelectorAll("path[data-stroke]");
      const arrow=group.querySelector("[data-direction]");
      const circle=group.querySelector("circle")!;
      const tag=group.querySelector<SVGGElement>("[data-label]")!;
      const leader=group.querySelector("line")!;
      let previous="";
      return ()=>{
        const pixels=line.map(p=>project(map,p));
        const [x,y]=project(map,dot);
        const invalid=!Number.isFinite(x+y) || pixels.some(([a,b])=>!Number.isFinite(a+b));
        group.style.display=invalid ? "none" : "";
        if(invalid)return;
        const d=line.length ? "M"+pixels.map(p=>p.map(n=>n.toFixed(2)).join(",")).join("L") : "";
        const w=map.getCanvas().clientWidth,h=map.getCanvas().clientHeight;
        const next=[d,x,y,w,h].join("/");
        if(previous===next)return;
        previous=next;
        for(const stroke of paths)stroke.setAttribute("d",d);
        arrow?.setAttribute("d",directionArrows(pixels));
        circle.setAttribute("cx",String(x));
        circle.setAttribute("cy",String(y));
        const tx=Math.min(w-86,Math.max(86,x)),ty=Math.min(h-19,Math.max(19,y+dy));
        // Leave room for the attribution and the phone's raised inspector.
        const show=x>=0 && x<=w && y>=0 && y<=h && h>=270;
        tag.style.display=leader.style.display=show ? "" : "none";
        tag.setAttribute("transform",`translate(${tx},${ty})`);
        leader.setAttribute("x1",String(x));
        leader.setAttribute("y1",String(y));
        leader.setAttribute("x2",String(tx));
        leader.setAttribute("y2",String(ty));
      };
    };
    const profile=section && sample && annotation("section",section.samples.map(lonLat),lonLat(sample),-35);
    const route=entry && annotation("runoff",entry.trace?.coordinates ?? [],lonLat(entry.entry),34);
    const draw=()=>{route?.();profile?.();};
    draw();
    map.on("render",draw);
    return ()=>{map.off("render",draw);};
  },[map,section,sample,entry]);
  if(!map || (!sample && !entry))return null;
  const line=(kind:string,stroke:string,colour:string,label:string)=>
    <g data-line={kind}>
      <path data-stroke="" stroke="white" strokeWidth={6} fill="none" strokeLinejoin="round" strokeLinecap="round"/>
      <path data-stroke="" stroke={stroke} strokeWidth={3} fill="none" strokeLinejoin="round" strokeLinecap="round"/>
      {kind==="runoff" && <path data-direction="" fill="none" stroke="#064882" strokeWidth="2.5" strokeLinecap="round"/>}
      <line stroke={colour} strokeWidth="2"/>
      <circle r={6} fill={colour} stroke="white" strokeWidth={2.5}/>
      <g data-label="">
        <rect x="-77" y="-14" width="154" height="28" fill={colour} stroke="white" strokeWidth={1.5} rx={6}/>
        <text y="4" fill="white" fontSize={12} fontWeight={630} textAnchor="middle">{label}</text>
      </g>
    </g>;
  return <svg className="gs-map" ref={svg} aria-hidden="true">
    {entry && control?.data?.runoff && index!=null && line("runoff","#006ed1","#075797",
      `Path ${index+1} · ${entryTotals(entry,control.data.runoff).litres.toLocaleString("en-AU",{maximumFractionDigits:1})} L`)}
    {sample && line("section","#173944","#a23e16",
      sample.distanceM.toFixed(1)+" m · "+(sample.groundAhd==null ? "No height" : sample.groundAhd.toFixed(1)+" m AHD"))}
  </svg>;
}
