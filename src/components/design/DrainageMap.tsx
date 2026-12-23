import { useEffect, useId, useMemo, useRef, useState, type PointerEvent } from "react";
import { Crosshair, Minus, Plus, Ruler } from "lucide-react";
import { format } from "@/lib/explorer/display";
import type { Shape } from "@/lib/explorer/types";
import { boundsOf, contains, nearestOnSegment, type Bounds, type Frame, type XY } from "@/lib/design/geometry";
import { hydroColours, waterDistance } from "@/lib/design/hydro-view";
import { scaleBarMetres } from "@/lib/design/scene";
import type { Catchment, DesignDetail, WaterAsset, WaterContext } from "@/lib/design/types";
import StreetBackdrop from "../sites/StreetBackdrop";
import { selectedAddress } from "@/lib/sites/client";
import { fit, screen, type Size, type View } from "@/lib/sites/map";
import styles from "./water.module.css";

export const colours:Record<string,string>={
  0:"#087e73",1:"#3265b2",2:"#a45318",3:"#7949a3",4:"#ac375c",
  footprint:"#354b55",study:"#126cc1",planning:"#c22760",
  mw_waterways:"#005cb4",mw_retarding_basins:"#864499",mw_wetlands_lakes:"#0b7a59",mw_waterway_structures:"#b54e12",
  ...hydroColours,
};
export const siteLayers=[["footprint","Buildings"],["planning","Flood planning"],["study","1% AEP study"]] as const;

type Props={
  frame:Frame;data:DesignDetail;water:WaterContext;near:boolean;selected?:Catchment|WaterAsset;
  hidden:string[];reset:number;focus:(item?:Catchment|WaterAsset)=>void;
};

function fitBox(b:Bounds,size:Size) {
  return fit({left:b.west,right:b.east,top:-b.north,bottom:-b.south},size,size.width<460 ? 39 : 55);
}

// Each horizontal slice produces inside intervals, including thin angled
// pieces that a regular lattice misses. Avoid holes and the address pin.
function labelPoint(shapes:Shape[],pin:XY) {
  let radius=0,centre:XY=[0,0];
  for (const shape of shapes) {
    const {west,south,east,north}=boundsOf([shape]);
    if (Math.min(east-west,north-south)<2*radius) continue;
    for (let j=1;j<20;j++) {
      const y=south+j*(north-south)/20;
      const edges:number[]=[];
      for (const ring of shape) ring.forEach(([a,b],k)=>{
        const [x1,y1]=ring[(k+1)%ring.length];
        if ((b>y)!==(y1>y)) edges.push(a+(y-b)*(x1-a)/(y1-b));
      });
      edges.sort((a,b)=>a-b);
      for (let i=1;i<edges.length;i+=2) {
        const left=edges[i-1],width=edges[i]-left;
        if (width<=2*radius) continue;
        for (const t of [.5,.25,.75]) {
          const p:XY=[left+width*t,y];
          let gap=Math.hypot(pin[0]-p[0],pin[1]-p[1])*.5;
          for (const ring of shape) for (let k=0;k<ring.length && gap>radius;k++) {
            const [x0,y0]=nearestOnSegment(p,ring[k],ring[(k+1)%ring.length]);
            gap=Math.min(gap,Math.hypot(p[0]-x0,p[1]-y0));
          }
          if (gap>radius && contains([shape],p)) {radius=gap;centre=p;}
        }
      }
    }
  }
  return {radius,centre};
}

// Number narrow parts outside the polygon with a leader. Keep a clear
// margin around other badges, the map controls and the pin.
function labels(regions:{label:ReturnType<typeof labelPoint>}[],view:View,size:Size,pin:XY) {
  const taken=[pin];
  return regions.map(({label:{centre:[x,y],radius}})=>{
    const [u,v]=screen(view,size,[x,-y]);
    if (!radius || u<0 || v<0 || u>size.width || v>size.height) return;
    const offsets=radius*view.scale>=15 ? [0] : [];
    const direction=u>size.width/2 ? 1 : -1;
    for (const dx of [...offsets,44*direction,-44*direction,72*direction,-72*direction]) {
      for (const dy of dx ? [-16,16,-35,35] : [0]) {
        const cx=u+dx,cy=v+dy;
        if (cx<17 || cy<17 || cx>size.width-17 || cy>size.height-17 ||
            (cx<65 && cy<79) || (cx<155 && cy>size.height-55) || (cx>size.width-72 && cy>size.height-146) ||
            taken.some(([a,b])=>Math.hypot(a-cx,b-cy)<32)) continue;
        taken.push([cx,cy]);
        return {u,v,cx,cy,leader:dx!==0};
      }
    }
  });
}
function StreetContext({frame,snapshot,size,view,radius}:{
  frame:Frame;snapshot:string;size:Size;view:View;radius:number;
}) {
  // Keep enough context for both views, even on long or multi-part sites.
  const {north,south,east,west}=frame.bounds;
  const b=boundsOf(frame.lots,radius+Math.max(180,(north-south)*.48,(east-west)*.48));
  const bbox=[...frame.world([b.west,b.south]),...frame.world([b.east,b.north])].join(",");
  return <StreetBackdrop origin={frame.origin} snapshot={snapshot} bbox={bbox} size={size} view={view} retryClass={styles.retry}/>;
}

function pathsFor(item:WaterAsset,frame:Frame) {
  return item.paths.flatMap((g):Shape[]=>g.type==="Point" ? [[[frame.local(g.coordinates)]]] :
    g.type==="LineString" ? [[g.coordinates.map(frame.local)]] : frame.project(g));
}

// Draw the same endpoints returned by the API, even for a line, a hole
// or a distant part of a multi-part property. Keep the ends clickable.
function Gap({from,to,metres}:{from:XY;to:XY;metres:number}) {
  const [x,y]=from,[u,v]=to;
  const length=Math.hypot(u-x,v-y);
  const label=waterDistance(metres);
  const width=label.length*7.4+14;
  // A vertical reading needs less room than a horizontal one.
  const room=Math.abs(u-x)>width+30 || Math.abs(v-y)>50;
  return <g pointerEvents="none" data-water-distance={metres} role="img" aria-label={"Mapped gap "+label}>
    <g transform={`translate(${x} ${y}) rotate(${Math.atan2(v-y,u-x)*180/Math.PI})`}>
      <path d={`M0 0H${length}M0 -5V5M${length} -5V5`} stroke="white" strokeWidth={4} fill="none"/>
      <path d={`M0 0H${length}`} stroke="#1c1a45" strokeWidth={1.7} strokeDasharray="5 4" fill="none"/>
      <path d={`M0 -5V5M${length} -5V5`} stroke="#1c1a45" strokeWidth={2}/>
    </g>
    {room && <g transform={`translate(${(x+u)/2} ${(y+v)/2})`}>
      <rect x={-width/2} y={-11} width={width} height={22} rx={5} fill="#1c1a45" stroke="white" strokeWidth={1.5}/>
      <text textAnchor="middle" y={4} fontSize={12} fontWeight={650} fill="white">{label}</text>
    </g>}
  </g>;
}

export default function DrainageMap({data,frame,water,near,selected,hidden,reset,focus}:Props) {
  const id=useId();
  const stage=useRef<HTMLDivElement>(null);
  const drag=useRef<{id:number;at:XY;view:View;moved:boolean;item?:string}>(undefined);
  const [size,resize]=useState<Size>({width:0,height:0});
  const [camera,move]=useState<{reset:number;view:View|"gap"}>();
  const {record}=selectedAddress(data.assessment);
  const pin=useMemo(()=>frame.local([record.lon,record.lat]),[frame,record]);
  const regions=useMemo(()=>water.catchments.map((row,index)=>{
    const shapes=row.geometry ? frame.project(row.geometry) : [];
    return {row,index,shapes,label:labelPoint(shapes,pin)};
  }),[frame,water,pin]);
  const assets=useMemo(()=>water.nearby.map(row=>({row,shapes:pathsFor(row,frame)})),[frame,water]);
  useEffect(()=>{
    const observer=new ResizeObserver(([entry])=>{
      const {width,height}=entry.contentRect;
      resize({width,height});
    });
    observer.observe(stage.current!);
    return ()=>observer.disconnect();
  },[]);
  const whole=fitBox(boundsOf(frame.lots,water.radiusM),size);
  const part=selected && ("layer" in selected ? assets.find(a=>a.row===selected) : regions.find(r=>r.row===selected));
  const gap=near && selected && "layer" in selected && !hidden.includes(selected.layer) &&
    selected.distanceLine?.coordinates.length===2 ? {
      ends:selected.distanceLine.coordinates.map(frame.local),metres:selected.distanceM,
    } : null;
  const min=whole.scale*.8,max=42;
  const manual=camera?.reset===reset ? camera.view : undefined;
  const fitted=!!gap && manual==="gap";
  function currentView():View {
    if (manual && manual!=="gap") return manual;
    if (manual==="gap" && gap) {
      // Refit on resize. Both endpoints need room clear of the corner controls.
      const [a,b]=gap.ends;
      const scale=Math.min(max,(size.width-144)/Math.max(1,Math.abs(a[0]-b[0])),
        (size.height-144)/Math.max(1,Math.abs(a[1]-b[1])));
      return {x:(a[0]+b[0])/2,y:-(a[1]+b[1])/2,scale:Math.max(min,scale)};
    }
    if (part?.shapes.length) {
      const extents=near ? boundsOf([...frame.lots,...part.shapes],5) : boundsOf(part.shapes);
      return fitBox(extents,size);
    }
    return near ? whole : fitBox(frame.bounds,size);
  }
  const view=currentView();
  const {scale}=view;
  const shift=(start:View,dx:number,dy:number,factor=1)=>{
    const scale=Math.max(min,Math.min(max,start.scale*factor));
    const {west,south,east,north}=boundsOf(frame.lots,water.radiusM);
    move({reset,view:{scale,x:Math.min(east,Math.max(west,start.x+dx/start.scale)),
      y:Math.min(-south,Math.max(-north,start.y+dy/start.scale))}});
  };
  function down(e:PointerEvent<SVGSVGElement>) {
    if (e.button!==0 || !e.isPrimary) return;
    const item=(e.target as Element).closest("[data-pick]")?.getAttribute("data-pick")??undefined;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current={id:e.pointerId,view,at:[e.clientX,e.clientY],moved:false,item};
  }
  function pan(e:PointerEvent<SVGSVGElement>) {
    const d=drag.current;
    if (d?.id!==e.pointerId) return;
    const x=d.at[0]-e.clientX,y=d.at[1]-e.clientY;
    if (Math.hypot(x,y)>4) d.moved=true;
    if (d.moved) shift(d.view,x,y);
  }
  function up(e:PointerEvent<SVGSVGElement>) {
    const d=drag.current;
    drag.current=undefined;
    if (d?.id!==e.pointerId || d.moved || !d.item) return;
    const item=water.catchments.find(r=>r.sourceId===d.item) ??
      water.nearby.find(a=>a.layer+"/"+a.sourceId===d.item);
    if (item) focus(item);
  }
  const project=([x,y]:XY)=>screen(view,size,[x,-y]);
  const path=(shapes:Shape[],line=false)=>shapes.flat().map(ring=>"M"+ring.map(p=>project(p).join(",")).join("L")+(line?"":"Z")).join("");
  const boundary=path(frame.lots);
  const [x,y]=project(pin);
  const badges=!near && !hidden.includes("catchments") ? labels(regions,view,size,[x,y]) : [];
  const metres=scaleBarMetres(scale);
  const depth=(row:WaterAsset)=>row===selected ? 3 : row.paths[0]?.type==="Point" ? 2 : row.paths[0]?.type==="LineString" ? 1 : 0;
  const order=[...assets].sort((a,b)=>depth(a.row)-depth(b.row));
  return <div className={styles.stage} ref={stage}>
    {!!size.width && <>
      <StreetContext view={view} frame={frame} size={size} radius={water.radiusM} snapshot={data.snapshot}/>
      <svg className={styles.plan} role="group" aria-label="Drainage plan" tabIndex={0} data-scale={scale}
        onPointerDown={down} onPointerMove={pan} onPointerUp={up} onPointerCancel={()=>{drag.current=undefined;}}
        onKeyDown={e=>{
          const delta:Record<string,XY>={ArrowLeft:[-52,0],ArrowRight:[52,0],ArrowUp:[0,-52],ArrowDown:[0,52]};
          if (Object.hasOwn(delta,e.key)) shift(view,...delta[e.key]);
          else if (e.key==="+" || e.key==="=" || e.key==="-") shift(view,0,0,e.key==="-" ? 1/1.6 : 1.6);
          else if (e.key==="Home") focus();
          else return;
          e.preventDefault();
        }}>
        <title>North up. Use the list to select a feature, arrow keys to pan, plus or minus to zoom and Home to reset.</title>
        <defs>
          <pattern id={id+"water"} width={7} height={7} patternTransform="rotate(38)" patternUnits="userSpaceOnUse">
            <path d="M0,0 V7" stroke="#075169" strokeWidth={2.4}/>
          </pattern>
          {["planning","study"].map((key,i)=><pattern key={key} id={id+key} width={7} height={7}
            patternTransform={"rotate("+(i?-38:38)+")"} patternUnits="userSpaceOnUse">
            <path d="M0,0 V7" stroke={colours[key]} strokeWidth={3}/>
          </pattern>)}
        </defs>
        <g fillRule="evenodd" strokeLinejoin="round" strokeLinecap="round">
          <path d={boundary} fill="white" stroke="white" strokeWidth={5}/>
          {!hidden.includes("catchments") && regions.map(({row,index,shapes})=>
            <path data-pick={row.sourceId} key={row.sourceId} d={path(shapes)} stroke="white" strokeWidth={2.2}
              fill={colours[index]} fillOpacity={row===selected ? .9 : near ? .22 : selected ? .27 : .72}>
              <title>{row.name} · {format(regions.length===1 ? 100 : row.percent,"%",2)}</title>
            </path>)}
          {siteLayers.map(([key])=>!hidden.includes(key) && <path key={key} pointerEvents="none"
            d={path(key==="footprint" ? frame.buildings : frame[key])} data-overlay={key}
            stroke={colours[key]} strokeWidth={key==="footprint" ? 1 : 1.8}
            fill={key==="footprint" ? "#223d5033" : "url(#"+id+key+")"}/>)}
          <path d={boundary} pointerEvents="none" fill="none" stroke="#1c1a45" strokeWidth={2}/>
          {gap && <Gap from={project(gap.ends[0])} to={project(gap.ends[1])} metres={gap.metres}/>}
          {near && order.map(({row,shapes})=>{
            if (hidden.includes(row.layer)) return null;
            const key=row.layer+"/"+row.sourceId,colour=colours[row.layer],chosen=row===selected;
            if (row.paths[0]?.type==="Point") {
              const [x,y]=project(shapes[0][0][0]);
              return <g key={key} data-pick={key} data-layer={row.layer} transform={`translate(${x} ${y})`}>
                <title>{row.name} · {format(row.distanceM,"m",2)} · {row.sourceId}</title>
                <circle r={12} fill={chosen ? colour : "transparent"} fillOpacity={.19}/>
                <circle r={chosen ? 7 : 5} stroke="white" strokeWidth={2} fill={colour}/>
                {chosen && <circle r={10} stroke={colour} strokeWidth={2} fill="none"/>}
              </g>;
            }
            const line=row.paths[0]?.type==="LineString";
            const d=path(shapes,line);
            return <g key={key} data-pick={key} data-layer={row.layer} fill={line ? "none" : colour}>
              <title>{row.name} · {row.sourceId}</title>
              <path d={d} stroke="white" fill="none" strokeWidth={chosen ? 7 : 4}/>
              <path d={d} stroke={colour} strokeDasharray={row.layer==="connectors" ? "3 5" : undefined} strokeWidth={chosen ? 3.5 : line ? 2.8 : 1.6}
                fillOpacity={chosen ? .64 : selected ? .14 : .37}/>
              <path d={d} fill="none" stroke="transparent" strokeWidth={10}/>
            </g>;
          })}
          {water.hydroOutline && !hidden.includes("waterbodies") && !hidden.includes("waterOverlap") &&
            <path data-overlay="waterOverlap" pointerEvents="none" d={path(frame.project(water.hydroOutline))}
              stroke="#075169" strokeWidth={1.5} fill={"url(#"+id+"water)"}/>}
          {badges.map((label,index)=>{
            if (!label) return null;
            const {row}=regions[index],{cx,cy,u,v,leader}=label;
            return <g key={row.sourceId} data-pick={row.sourceId}>
              {leader && <>
                <path d={`M${u},${v}L${cx},${cy}`} stroke="white" strokeWidth={4}/>
                <path d={`M${u},${v}L${cx},${cy}`} stroke={colours[index]} strokeWidth={1.5}/>
                <circle cx={u} cy={v} r={3.5} fill={colours[index]} stroke="white" strokeWidth={1.5}/>
              </>}
              <circle data-label={index+1} cx={cx} cy={cy} r={12} stroke="white" strokeWidth={2} fill={colours[index]}/>
              <text x={cx} y={cy+4.5} textAnchor="middle" fontSize={13} fontWeight={660} fill="white">{index+1}</text>
            </g>;
          })}
          <g data-pin={record.id} pointerEvents="none">
            <circle cx={x} cy={y} r={8} stroke="white" strokeWidth={3} fill="#1c1a45"/>
            <circle cx={x} cy={y} r={2.5} fill="white"/>
          </g>
        </g>
      </svg>
      <div className={styles.compass} aria-hidden>N<svg width="16" height="18" viewBox="0 0 16 18">
        <path fill="#1c1a45" d="M8 0L15 17L8 13L1 17Z"/><path fill="white" d="M8 4L13 15L8 12Z"/></svg></div>
      <div className={styles.scale}><span style={{width:metres*scale}}/>{format(metres,"m",2)}</div>
      {gap && <button type="button" className={styles.gap} onClick={()=>move(fitted ? undefined : {reset,view:"gap"})} aria-pressed={fitted}>
        <Ruler size={16} aria-hidden/>{fitted ? "Full view" : "Measure gap"}
      </button>}
      <div className={styles.zoom} role="group" aria-label="Map controls">
        <button onClick={()=>shift(view,0,0,1.6)} disabled={scale>=max} aria-label="Zoom in"><Plus size={18}/></button>
        <button onClick={()=>shift(view,0,0,1/1.6)} disabled={scale<=min} aria-label="Zoom out"><Minus size={18}/></button>
        <button onClick={()=>focus()} aria-label="Reset map"><Crosshair size={18}/></button>
      </div>
    </>}
  </div>;
}
