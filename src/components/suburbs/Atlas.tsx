"use client";

import { useEffect,useMemo,useRef,useState } from "react";
import type { LeafletMouseEvent } from "leaflet";
import { useEvidence } from "../../lib/evidence-client";
import { metric } from "../../lib/suburbs/format";
import { regionBounds,states,type MapPart,type MapRow,type Measure } from "../../lib/suburbs/types";
import { MapFrame,fit,type Frame,type View } from "./MapFrame";
import { Failure,Loading } from "./MapNotice";

const labels:[string,number,number][]=[
  ["Perth",115.86,-31.96],["Adelaide",138.6,-34.93],["Melbourne",144.96,-37.81],["Brisbane",153.03,-27.47],
  ["Sydney",151.21,-33.87],["Hobart",147.33,-42.88],["Darwin",130.84,-12.46],["Canberra",149.13,-35.28],
  ["Townsville",146.82,-19.26],["Alice Springs",133.88,-23.7],["Broome",122.24,-17.96],
  ["Cairns",145.78,-16.92],["Newcastle",151.78,-32.93],["Bendigo",144.28,-36.75],["Ballarat",143.85,-37.56],
  ["Geelong",144.36,-38.15],["Mildura",142.16,-34.18],["Launceston",147.14,-41.44],
  ["Albany",117.88,-35.02],["Dubbo",148.6,-32.25],["Toowoomba",151.95,-27.56],["Port Augusta",137.77,-32.49],
];
const steps:Record<Measure,number[]>={
  population:[100,500,2000,5000,15000],income:[900,1300,1700,2100,2600],price:[300000,500000,750000,1000000,1500000],
  rent:[150,250,350,450,600],growth:[-10,0,5,10,20],amenities:[10,25,50,75,90],elevation:[10,50,150,300,600],
  flood:[.01,1,5,20,50],bushfire:[1,20,50,80,99],planning:[10,25,50,80,99],properties:[1,100,500,1000,3000],
};
const colours=["#fbe9b5","#e6cdbf","#b9b0dc","#8583cd","#54509f","#2b2868"];
const missing="#d3d3df";

type Feature={sal:string;path:Path2D;coarse:Path2D;left:number;top:number;right:number;bottom:number};
const latY=(lat:number)=>128-128*Math.asinh(Math.tan(lat*Math.PI/180))/Math.PI;
const lonX=(lon:number)=>128+lon*256/360;

function shapes(part:MapPart):Feature[] {
  return part.map(([sal,rings])=>{
    const path=new Path2D(),coarse=new Path2D();
    let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
    for (const ring of rings) {
      let lon=0,lat=0,u=0,v=0;
      for (let i=0;i<ring.length;i+=2) {
        lon+=ring[i];lat+=ring[i+1];
        const x=lonX(lon/1e6),y=latY(lat/1e6);
        left=Math.min(left,x);top=Math.min(top,y);right=Math.max(right,x);bottom=Math.max(bottom,y);
        if (i===0) {path.moveTo(x,y);coarse.moveTo(x,y);u=x;v=y;}
        else {
          path.lineTo(x,y);
          if (Math.abs(x-u)+Math.abs(y-v)>.012) {coarse.lineTo(x,y);u=x;v=y;}
        }
      }
      path.closePath();coarse.closePath();
    }
    return {sal,path,coarse,left,right,top,bottom};
  });
}

// Cache decoded geometry for one immutable release. Selection changes only
// replace the values, keeping the geometry out of the evidence reader.
let saved={version:"",parts:new Map<string,Feature[]>()};
function useShapes(version:string,state:string) {
  const [record,setRecord]=useState<{key:string;items:Feature[];remaining:number;failed?:boolean}>();
  const [attempt,retry]=useState(0);
  const key=version+"/"+state+"/"+attempt;
  useEffect(()=>{
    const controller=new AbortController();
    const {signal}=controller;
    if (saved.version!==version) saved={version,parts:new Map()};
    const cache=saved.parts;
    const required=state ? [state] : states;
    let frame=0;
    const update=()=>{
      cancelAnimationFrame(frame);
      frame=requestAnimationFrame(()=>{
        if (signal.aborted) return;
        const remaining=required.filter(s=>!cache.has(s)).length;
        setRecord({key,items:required.flatMap(s=>cache.get(s)??[]),remaining});
      });
    };
    update();
    Promise.all(required.map(async region=>{
      if (cache.has(region)) return;
      const response=await fetch("/api/suburbs/map?"+new URLSearchParams({part:region,version}),{signal});
      if (!response.ok) throw Error();
      const part:MapPart=await response.json();
      if (signal.aborted) return;
      cache.set(region,shapes(part));
      update();
    })).catch(()=>{
      if (signal.aborted) return;
      controller.abort();cancelAnimationFrame(frame);
      setRecord({key,items:[],remaining:0,failed:true});
    });
    return ()=>{controller.abort();cancelAnimationFrame(frame);};
  },[version,state,key]);
  return {record:record?.key===key ? record : null,retry:()=>retry(a=>a+1)};
}

function colour(value:number|null,measure:Measure) {
  return value==null ? missing : colours[steps[measure].filter(edge=>value>=edge).length];
}
function legendLabel(value:number,measure:Measure) {
  if (measure==="price") return "$"+(value>=1e6 ? value/1e6+"m" : value/1000+"k");
  if (measure==="population" && value>=1000) return value/1000+"k";
  return metric(measure,value);
}

export const coverageBands=[
  ["Unavailable","#d3d3df"],["Measured","#368dba"],["Estimated","#e9ae44"],["Verified","#0e6a52"],
] as const;
type Coverage={estimated:boolean;verified:ReadonlySet<string>};
function band(row:MapRow,coverage:Coverage) {
  return coverageBands[coverage.verified.has(row[0]) ? 3 : row[3]==null ? 0 : coverage.estimated ? 2 : 1];
}
type Props={coverage?:Coverage;version:string;selection:string;measure:Measure;state:string;view:string|null;
  onChange:(v:View,initial?:boolean)=>void;onPick:(item:MapRow)=>void;highlight?:string};
const empty:Feature[]=[];
function Plot({frame,items,rows,onPick,measure,highlight,state,selection,view,coverage}:Props & {frame:Frame;items:Feature[];rows:Map<string,MapRow>}) {
  const {map,L}=frame;
  const [tip,setTip]=useState<{name:string;value:string;x:number;y:number}>();
  const pick=useRef(onPick);
  useEffect(()=>{pick.current=onPick;},[onPick]);
  const previous=useRef({state,selection:view ? selection : ""});
  useEffect(()=>{
    if (previous.current.state!==state) {
      previous.current={state,selection};fit(map,regionBounds(state),24,11);
    }
    if (!rows.size || !items.length || previous.current.selection===selection) return;
    const changed=new URLSearchParams(previous.current.selection).get("q")!==new URLSearchParams(selection).get("q");
    if (changed && rows.size<=25 && new URLSearchParams(selection).get("q")) {
      const matches=items.filter(f=>rows.has(f.sal));
      if (matches.length!==rows.size) return;
      const a=map.unproject([Math.min(...matches.map(f=>f.left)),Math.min(...matches.map(f=>f.top))],0);
      const b=map.unproject([Math.max(...matches.map(f=>f.right)),Math.max(...matches.map(f=>f.bottom))],0);
      fit(map,[a.lng,b.lat,b.lng,a.lat],34,12);
    } else if (changed && !new URLSearchParams(selection).get("q")) fit(map,regionBounds(state),24,11);
    previous.current={state,selection};
  },[map,state,selection,items,rows]);
  useEffect(()=>{
    const canvas=document.createElement("canvas");
    canvas.setAttribute("aria-hidden","true");
    canvas.style.position="absolute";
    canvas.style.pointerEvents="none";
    map.getPanes().overlayPane.appendChild(canvas);
    // Thousands of small polygons are substantially cheaper on a CPU canvas
    // than flushing individual GPU paths, especially with software WebGL.
    const ctx=canvas.getContext("2d",{willReadFrequently:true})!;
    let scale=1,ox=0,oy=0;
    let visible:Feature[]=[];
    let selected:Feature|undefined;
    function draw() {
      const dpr=Math.min(2,window.devicePixelRatio||1);
      const {x:w,y:h}=map.getSize();
      canvas.width=w*dpr;canvas.height=h*dpr;
      canvas.style.width=w+"px";canvas.style.height=h+"px";
      L.DomUtil.setPosition(canvas,map.containerPointToLayerPoint([0,0]));
      const origin=map.project(map.containerPointToLatLng([0,0]));
      scale=2**map.getZoom();
      ox=origin.x;oy=origin.y;
      const left=ox/scale,top=oy/scale,right=(ox+w)/scale,bottom=(oy+h)/scale;
      visible=items.filter(f=>f.right>=left && f.bottom>=top && f.left<=right && f.top<=bottom);
      ctx.setTransform(dpr*scale,0,0,dpr*scale,-dpr*ox,-dpr*oy);
      ctx.lineJoin="round";
      ctx.lineWidth=(map.getZoom()<6?.36:.75)/scale;
      selected=undefined;
      for (const item of visible) {
        const row=rows.get(item.sal);
        ctx.fillStyle=row ? (coverage ? band(row,coverage)[1] : colour(row[3],measure)) : "#e9e8f3";
        const small=map.getZoom()<6;
        const shape=small ? item.coarse??item.path : item.path;
        if (small && (item.right-item.left)*scale<1.2 && (item.bottom-item.top)*scale<1.2) {
          ctx.fillRect(item.left,item.top,1/scale,1/scale);
        } else {
          ctx.strokeStyle=small ? ctx.fillStyle : "rgba(255,255,255,.7)";
          ctx.fill(shape,"evenodd");ctx.stroke(shape);
        }
        if (item.sal===highlight) selected=item;
      }
      if (selected) {
        ctx.strokeStyle="#1c1a45";ctx.lineWidth=2.5/scale;ctx.stroke(selected.path);
      }
      ctx.setTransform(dpr,0,0,dpr,0,0);
      const placed:number[][]=[];
      const text=(name:string,x:number,y:number,point=true)=>{
        if (x<6 || x>w-8 || y<10 || y>h-28) return;
        const width=ctx.measureText(name).width;
        const start=x+width+(y<135?60:18)>w ? x-width-7 : x+7;
        if (start<1 || (y<53 && start<160)) return;
        if (placed.some(([a,b,c])=>Math.abs(b-y)<18 && start<c+8 && start+width>a-8)) return;
        placed.push([start,y,start+width]);
        ctx.lineWidth=3;ctx.strokeStyle="rgba(255,255,255,.92)";ctx.fillStyle="#1c1a45";ctx.lineJoin="round";
        if (point) {ctx.beginPath();ctx.arc(x,y,2.4,0,2*Math.PI);ctx.stroke();ctx.fill();}
        ctx.strokeText(name,start,y+4);ctx.fillText(name,start,y+4);
      };
      ctx.font="600 11px system-ui";
      if (map.getZoom()<9) for (const [i,[name,lon,lat]] of labels.entries()) {
        if (map.getZoom()<5.5 && i>9) break;
        text(name,lonX(lon)*scale-ox,latY(lat)*scale-oy);
      }
      if (map.getZoom()>=8 || rows.size<16) {
        for (const f of visible) {
          const row=rows.get(f.sal);
          if (row && ((f.right-f.left)*scale>42 || rows.size<16)) text(row[1],lonX(row[4])*scale-ox,latY(row[5])*scale-oy,false);
        }
      }
      ctx.resetTransform();
    }
    function hit(p:LeafletMouseEvent) {
      const x=(p.containerPoint.x+ox)/scale,y=(p.containerPoint.y+oy)/scale;
      for (let i=visible.length-1;i>=0;i--) {
        const f=visible[i];
        if (x>=f.left && x<=f.right && y>=f.top && y<=f.bottom && rows.has(f.sal) &&
          ctx.isPointInPath(f.path,x,y,"evenodd")) return rows.get(f.sal);
      }
    }
    const clear=()=>{setTip(undefined);map.getContainer().style.cursor="";};
    const hover=(p:LeafletMouseEvent)=>{
      const row=hit(p);
      if (!row) {clear();return;}
      map.getContainer().style.cursor="pointer";
      setTip({name:row[1]+" · "+states[Number(row[0][0])-1],value:coverage ? band(row,coverage)[0] : metric(measure,row[3]),
        x:Math.max(8,Math.min(p.containerPoint.x+12,map.getSize().x-184)),y:Math.max(10,p.containerPoint.y-68)});
    };
    const click=(p:LeafletMouseEvent)=>{const row=hit(p);if (row) pick.current(row);};
    draw();
    map.on("moveend resize",draw).on("mousemove",hover).on("mouseout movestart",clear).on("click",click);
    return ()=>{map.off("moveend resize",draw).off("mousemove",hover).off("mouseout movestart",clear).off("click",click);
      canvas.remove();map.getContainer().style.cursor="";};
  },[L,map,items,measure,rows,highlight,coverage]);
  return tip && <div className="su-tooltip" style={{left:tip.x,top:tip.y}}>{tip.name}<strong>{tip.value}</strong></div>;
}

export default function Atlas(props:Props) {
  const {measure,version,selection,state,view}=props;
  const {record,retry}=useShapes(version,state);
  const data=useEvidence<MapRow[]>("/api/suburbs/map?"+selection);
  const rows=useMemo(()=>new Map(data.data?.map(r=>[r[0],r])),[data.data]);
  return <>
    <MapFrame label="Localities across Australia" bounds={regionBounds(state)} initial={view} changed={props.onChange} national>
      {frame=><Plot {...props} frame={frame} items={record?.items??empty} rows={rows}/>}
    </MapFrame>
    {props.coverage ? <div className="sq-bands">{coverageBands.map(([label,fill])=>
      <span key={label}><i style={{background:fill}}/>{label}</span>)}</div> : <div className="su-legend">
      <span className="su-ramp">{colours.map(c=><i key={c} style={{background:c}}/>)}</span>
      <span className="su-steps">{steps[measure].map(v=><span key={v}>{legendLabel(v,measure)}</span>)}</span>
      <span className="su-missing"><i style={{background:missing}}/>Unknown</span>
    </div>}
    {(data.pending || !record || !!record.remaining) && <div className="su-progress"><Loading text={!record?.remaining ? "Updating map…" : "Loading boundaries…"}/></div>}
    {(record?.failed || data.error) && <div className="su-progress"><Failure message={data.error??"Boundary layer unavailable."} retry={record?.failed ? retry : data.retry}/></div>}
  </>;
}
