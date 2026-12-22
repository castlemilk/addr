import { useEffect, useId, useState } from "react";
import { kinds, type HistoryPacket, type Kind } from "@/lib/history/types";
import { pathOf } from "@/lib/scenarios/cartography";

export type Comparison = NonNullable<HistoryPacket["panel"]>;
export type PhotoView = {zoom:number; overlap?:boolean; point?:number; centre?:[number,number]};
type Camera = {x:number; y:number; w:number; h:number; ratio:number; centreX:number; centreY:number};
const colours:Record<Kind,string>={roof:"#fff",canopy:"#9bffad",paving:"#70e9ff",other:"#dedfda"};

// A pair is one piece of evidence. Never reveal a thumbnail, one side or a
// previous address while another image is missing or still being validated.
export function usePhotoPair({frame,images}:Comparison) {
  const [attempt,retry]=useState(0);
  const [load,setLoad]=useState<{images:Comparison["images"];attempt:number;ok:boolean}>();
  useEffect(()=>{
    let active=true;
    const photos=images.map(({href})=>{
      const image=new Image();
      image.src=href;
      return image;
    });
    Promise.all(photos.map(image=>image.decode())).then(()=>{
      const ok=photos.length===2 && photos.every(photo=>
        photo.naturalWidth===frame.width && photo.naturalHeight===frame.height);
      if (active) setLoad({images,attempt,ok});
    }).catch(()=>{if (active) setLoad({images,attempt,ok:false});});
    return ()=>{active=false;};
  },[attempt,images,frame]);
  const state=load?.images!==images || load.attempt!==attempt ? "loading" : load.ok ? "ready" : "error";
  return {state,retry:()=>retry(n=>n+1),fail:()=>setLoad({images,attempt,ok:false})};
}

export function camera(panel:Comparison,view:PhotoView,width:number,height:number):Camera {
  const {bounds,centres,frame}=panel;
  const target=view.overlap ? panel.overlap : bounds;
  const point=view.point==null ? undefined : centres[view.point];
  const [centreX,centreY]=view.centre ?? point ?? [target.left+target.width/2,target.top+target.height/2];
  const fit=Math.max((target.width+20)/width,(target.height+20)/height)*1.12;
  const ratio=(point ? Math.min(fit,24/frame.step/Math.min(height,width)) : fit)/view.zoom;
  const w=ratio*width,h=ratio*height;
  return {x:centreX-w/2,y:centreY-h/2,w,h,ratio,centreX,centreY};
}

export function PhotoThumbnail({panel,index,point}:{panel:Comparison;index:number;point?:number}) {
  const {frame,overlap}=panel;
  const [x,y]=point==null ? [overlap.left+overlap.width/2,overlap.top+overlap.height/2] : panel.centres[point];
  const span=point==null ? Math.max(overlap.width,overlap.height)*.94 : 16/frame.step;
  return <svg aria-hidden="true" viewBox={[x-span/2,y-span/2,span,span].join(" ")} preserveAspectRatio="xMidYMid slice">
    <image href={panel.images[index].href} width={frame.width} height={frame.height}/>
  </svg>;
}

// Both panes use the same projected camera and masks. Move the clip, never
// stretch one acquisition or compare pixels outside the shared registration.
export function PhotoImage({panel,camera,position,label,ready,fail,point,active,flags,shade,edges}:{
  panel:Comparison;camera:Camera;position:number;label:string;ready:boolean;fail:()=>void;
  point?:number;active?:Kind;flags?:boolean;shade?:boolean;edges?:boolean;
}) {
  const id=useId().replaceAll(":","");
  const url=(name:string)=>"url(#"+id+name+")";
  const {frame}=panel;
  const {x,y,w,h,ratio}=camera;
  const line=w*position/100;
  const focus=point==null ? undefined : panel.centres[point];
  const boundary=pathOf(panel.lot);
  const stroke={vectorEffect:"non-scaling-stroke" as const,fill:"none"};
  return <svg viewBox={[x,y,w,h].join(" ")} role="img" aria-label={label}
    style={{visibility:ready ? undefined : "hidden"}}>
    <defs>
      <clipPath id={id+"lot"}><path d={boundary} clipRule="evenodd"/></clipPath>
      <clipPath id={id+"shared"}><path d={panel.mask}/></clipPath>
      <pattern id={id+"unknown"} patternUnits="userSpaceOnUse" width={20*ratio} height={20*ratio}>
        <rect width={20*ratio} height={20*ratio} fill="#17363a"/>
        <path d={"M0 "+20*ratio+"V0H"+20*ratio} fill="none" stroke="#37565b" strokeWidth={1.5*ratio}/>
      </pattern>
      <pattern id={id+"dark"} patternUnits="userSpaceOnUse" width={8*ratio} height={8*ratio}>
        <path d={"M0 "+8*ratio+"L"+8*ratio+" 0"} stroke="#d4e6ff" strokeWidth={1.4*ratio}/>
      </pattern>
    </defs>
    <rect x={x} y={y} width={w} height={h} fill="#10272d"/>
    {ready && panel.images.map(({href,digest},i)=>{
      const width=i ? w-line : line;
      return width>0 && <g key={digest}>
        <defs>
          <clipPath id={id+"side"+i}><rect x={i ? x+line : x} y={y} width={width} height={h}/></clipPath>
          <image id={id+"view"+i} href={href} width={frame.width} height={frame.height} onError={fail}/>
        </defs>
        <g clipPath={url("side"+i)}>
          <use href={"#"+id+"view"+i} opacity=".62"/>
          <use href={"#"+id+"view"+i} clipPath={url("shared")}/>
        </g>
      </g>;
    })}
    <g clipPath={url("lot")}>
      <path d={boundary+panel.mask} fillRule="evenodd" fill={url("unknown")}/>
      {shade && <path d={panel.excluded} fill={url("dark")} shapeRendering="crispEdges"/>}
      {flags && panel.differences.map((d,i)=>d && (!active || active===kinds[i]) &&
        <path key={i} d={d} data-change={kinds[i]} fill="#ffab27" fillOpacity=".44" shapeRendering="crispEdges"/>)}
      {edges && kinds.map(kind=>(!active || active==="other" || active===kind) && panel.context[kind].map((shape,i)=>
        <g key={kind+i} data-outline={kind}>
          <path {...stroke} d={pathOf(shape)} stroke="#0e252d" strokeWidth={3}/>
          <path {...stroke} d={pathOf(shape)} stroke={colours[kind]} strokeWidth={1.8} strokeDasharray="5 3"/>
        </g>))}
    </g>
    <path d={boundary} {...stroke} stroke="#12242e" strokeWidth={5}/>
    <path d={boundary} {...stroke} stroke="#fff" strokeWidth={2.5}/>
    {focus && <circle data-focused="" cx={focus[0]} cy={focus[1]} r={16*ratio} stroke="white" strokeWidth={2} {...stroke}/>}
  </svg>;
}
