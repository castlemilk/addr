"use client";

import { useEffect,useRef,useState } from "react";
import { useRouter } from "next/navigation";
import type { LeafletMouseEvent } from "leaflet";
import { useEvidence } from "@/lib/evidence-client";
import { number,streetLabel } from "@/lib/suburbs/format";
import { locationPath,type Address,type Boundary,type ParcelLayer,type ParcelOutline,type PinLayer,type Point,type Shape,type Suburb } from "@/lib/suburbs/types";
import { MapFrame,currentView,fit,type Frame,type View } from "./MapFrame";
import { Failure,Loading } from "./MapNotice";

export type BoundaryRead=ReturnType<typeof useEvidence<Boundary>>;
type Props={s:Suburb;version:string;boundary:BoundaryRead;neighbours?:Suburb[];pins?:PinLayer;filter?:string;
  selected?:Address|null;parcel?:Shape|null;view?:string|null;onView?:(v:View,initial?:boolean)=>void;onPin?:(p:Point)=>void;onParcel?:(p:ParcelOutline)=>void};

function Outline({frame:{L,map},s,version,boundary:{data:boundary},neighbours}:Props & {frame:Frame}) {
  const router=useRouter();
  const {data}=useEvidence<[string,Shape][]>(neighbours?.length ? "/api/suburbs/map?"+new URLSearchParams({context:s.salCode,version}) : undefined);
  useEffect(()=>{
    const layers=L.layerGroup().addTo(map);
    if (data && neighbours) {
      for (const [code,geometry] of data) {
        const n=neighbours.find(v=>v.salCode===code);
        if (!n) continue;
        const shape=L.geoJSON(geometry,{style:{color:"#b9b6dc",weight:1.2,fillColor:"#ffffff",fillOpacity:1}})
          .on("click",()=>router.push(locationPath(n))).addTo(layers);
        const label=document.createElement("span");
        label.textContent=n.name;
        shape.bindTooltip(label,{permanent:true,direction:"center",className:"su-local-label"});
      }
    }
    if (boundary) {
      const outline=L.geoJSON(boundary.geometry,{interactive:!!neighbours,
        style:{color:"#1c1a45",weight:neighbours?2.35:1.5,fillColor:neighbours?"#ffd21f":"#e9e7f7",fillOpacity:neighbours?.length ? .8 : .65}})
        .addTo(layers);
      if (neighbours) {
        outline.on("click",()=>document.getElementById("properties")?.scrollIntoView({block:"start"}));
        const label=document.createElement("strong");
        label.textContent=s.name;
        outline.bindTooltip(label,{permanent:true,direction:"center",className:"su-local-label su-local-name"});
      }
    }
    return ()=>{layers.remove();};
  },[L,map,boundary,data,s,neighbours,router]);
  return null;
}
function parcelPath(map:Frame["map"],shape:Shape) {
  const path=new Path2D();
  const polygons=shape.type==="Polygon" ? [shape.coordinates] : shape.coordinates;
  for (const polygon of polygons) {
    for (const ring of polygon) {
      ring.forEach(([lon,lat],i)=>{
        const {x,y}=map.latLngToContainerPoint([lat,lon]);
        if (i) path.lineTo(x,y);
        else path.moveTo(x,y);
      });
      path.closePath();
    }
  }
  return path;
}

function Pins({frame:{map,L},pins,onPin,onParcel,filter,s,version}:Props & {frame:Frame}) {
  const [tip,setTip]=useState<{text:string;x:number;y:number}>();
  const [viewport,setViewport]=useState<string>();
  const select=useRef({onPin,onParcel});
  useEffect(()=>{select.current={onPin,onParcel};},[onPin,onParcel]);
  useEffect(()=>{
    const update=()=>setViewport(map.getZoom()>=16 ? currentView(map).bounds : undefined);
    map.on("moveend resize",update);
    const initial=requestAnimationFrame(update);
    return ()=>{map.off("moveend resize",update);cancelAnimationFrame(initial);};
  },[map]);
  const outlines=useEvidence<ParcelLayer>(viewport && filter!=null && pins ?
    "/api/suburbs/map?"+new URLSearchParams({sal:s.salCode,version,outlines:viewport})+(filter ? "&"+filter : "") : undefined);
  const lots=outlines.data?.outlines;
  useEffect(()=>{
    if (!pins) return;
    // One display point per exact coordinate, never one point per unit.
    const canvas=document.createElement("canvas");
    canvas.style.cssText="position:absolute;pointer-events:none";
    map.getPanes().overlayPane.appendChild(canvas);
    const ctx=canvas.getContext("2d",{willReadFrequently:true})!;
    let points:[Point,number,number][]=[];
    let paths:[ParcelOutline,Path2D][]=[];
    function draw() {
      const {x:w,y:h}=map.getSize();
      const dpr=Math.min(2,window.devicePixelRatio||1);
      canvas.width=w*dpr;canvas.height=h*dpr;
      canvas.style.width=w+"px";canvas.style.height=h+"px";
      L.DomUtil.setPosition(canvas,map.containerPointToLayerPoint([0,0]));
      ctx.scale(dpr,dpr);
      paths=[];
      if (lots && viewport===currentView(map).bounds) {
        ctx.strokeStyle="#8f8bc9";ctx.lineWidth=1;
        for (const lot of lots) {
          const path=parcelPath(map,lot.geometry);
          ctx.stroke(path);
          paths.push([lot,path]);
        }
      }
      const radius=Math.max(1.3,Math.min(5,map.getZoom()-12.2));
      points=[];
      for (const p of pins!.pins) {
        const {x,y}=map.latLngToContainerPoint([p[2],p[1]]);
        if (x<0 || x>w || y<0 || y>h) continue;
        const shared=p[3]>1;
        ctx.beginPath();ctx.arc(x,y,radius+(shared?1:0),0,Math.PI*2);
        ctx.fillStyle=shared?"#e2583a":"#1c1a45";ctx.fill();
        if (radius>=3) {ctx.strokeStyle="#fff";ctx.lineWidth=1;ctx.stroke();}
        points.push([p,x,y]);
      }
      // Hit testing below receives CSS pixels, even on a high-DPI screen.
      ctx.resetTransform();
    }
    function hit({containerPoint:{x,y}}:LeafletMouseEvent) {
      let found:Point|undefined,minimum=90;
      for (const [p,px,py] of points) {
        const d=(x-px)**2+(y-py)**2;
        if (d<minimum) {found=p;minimum=d;}
      }
      if (found) return {point:found,text:found[3]>1 ? number(found[3])+" matching addresses" : streetLabel(found[4])};
      const matches=paths.filter(([,path])=>ctx.isPointInPath(path,x,y,"evenodd"));
      if (matches.length>1) return {text:"Overlapping parcels. Choose a pin or address."};
      const lot=matches[0]?.[0];
      if (lot) return {lot,text:lot.count>1 ? number(lot.count)+" addresses on this parcel" : streetLabel(lot.label)+" · Parcel"};
    }
    const click=(e:LeafletMouseEvent)=>{
      const result=hit(e);
      if (result?.point) select.current.onPin?.(result.point);
      else if (result?.lot) select.current.onParcel?.(result.lot);
      else if (result) hover(e);
    };
    const clear=()=>{map.getContainer().style.cursor="";setTip(undefined);};
    const hover=(e:LeafletMouseEvent)=>{
      const p=hit(e);
      if (!p) {clear();return;}
      map.getContainer().style.cursor=p.lot || p.point ? "pointer" : "";
      setTip({x:Math.max(6,Math.min(map.getSize().x-186,e.containerPoint.x+8)),y:Math.max(10,e.containerPoint.y-60),
        text:p.text});
    };
    draw();map.on("moveend resize",draw).on("click",click).on("mousemove",hover).on("movestart mouseout",clear);
    return ()=>{map.off("moveend resize",draw).off("click",click).off("mousemove",hover).off("movestart mouseout",clear);
      map.getContainer().style.cursor="";canvas.remove();};
  },[L,map,pins,lots,viewport]);
  return <>
    {tip && <div className="su-tooltip" style={{left:tip.x,top:tip.y}}>{tip.text}</div>}
    {!!lots?.length && <span role="status" className="sr-only">{number(lots.length)} parcel {lots.length===1 ? "outline" : "outlines"} in view</span>}
    {outlines.data?.limited && <div className="su-map-warning">Zoom in for parcel outlines.</div>}
    {outlines.error && <div className="su-map-warning">Outlines unavailable. <button className="su-text" onClick={outlines.retry}>Retry</button></div>}
  </>;
}
function Focus({frame:{L,map},s,pins,selected,parcel,view,filter}:Props & {frame:Frame}) {
  const last=useRef<{filter?:string;uuid?:string;restored:boolean}>({restored:false});
  useEffect(()=>{
    const layers=L.layerGroup().addTo(map);
    const restore=!!view && !last.current.restored;
    if (selected) {
      const lot=parcel && L.geoJSON(parcel,{interactive:false,style:{color:"#1c1a45",weight:3,fillColor:"#ffd21f",fillOpacity:.65}}).addTo(layers);
      const pin=L.circleMarker([selected.lat,selected.lon],{radius:8,color:"white",weight:3,fillColor:"#1c1a45",fillOpacity:1,interactive:false}).addTo(layers);
      if (!restore && last.current.uuid!==selected.uuid) {
        if (lot) map.fitBounds(lot.getBounds().extend(pin.getLatLng()),{padding:[34,34],animate:false,maxZoom:20});
        else map.setView(pin.getLatLng(),18,{animate:false});
      }
      last.current={filter,uuid:selected.uuid,restored:true};
    } else if (pins && filter!==undefined) {
      if (!restore && (last.current.filter!==filter || last.current.uuid)) {
        if (filter && pins.pins.length) map.fitBounds(L.latLngBounds(pins.pins.map(p=>[p[2],p[1]])),{padding:[35,35],maxZoom:18,animate:false});
        else fit(map,s.bounds);
      }
      last.current={filter,restored:true};
    }
    return ()=>{layers.remove();};
  },[map,L,selected,parcel,view,filter,pins,s.bounds]);
  return null;
}

export default function LocalMap(props:Props) {
  const {s,view,onView,boundary}=props;
  return <MapFrame bounds={s.bounds} initial={view??null} label={s.name+(props.onPin?" property pins":" locality boundary")} changed={onView}>
    {frame=><>
      <Outline frame={frame} {...props}/>
      {props.onPin && <Pins frame={frame} {...props}/>}
      {(props.onPin || props.selected) && <Focus frame={frame} {...props}/>}
      {boundary.pending && <div className="su-progress"><Loading text="Loading boundary…"/></div>}
      {boundary.error && <div className="su-progress"><Failure message={boundary.error} retry={boundary.retry}/></div>}
    </>}
  </MapFrame>;
}
