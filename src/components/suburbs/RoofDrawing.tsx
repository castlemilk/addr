"use client";

import { useMemo,useRef,useState,type PointerEvent } from "react";
import { RotateCcw,RotateCw } from "lucide-react";
import { facetLoops,ramp,type RoofModel } from "@/lib/sites/roof";
import ui from "./report.module.css";

export type Mesh=Pick<RoofModel,"points"|"groups"|"profile"|"catchment">;
type Spot=[number,number];
const tilt=.6,rise=.9;

/** Clay in even light. The face's own direction decides how bright it is. */
function clay({pitchDegrees,bearing}:Mesh["catchment"]["facets"][number]) {
  const pitch=pitchDegrees*Math.PI/180,way=(bearing??0)*Math.PI/180;
  const [east,north,up]=[Math.sin(way)*Math.sin(pitch),Math.cos(way)*Math.sin(pitch),Math.cos(pitch)];
  return ramp(["#7a2a24","#f0694a"],Math.max(.15,up*.7+north*.35-east*.5));
}

/** This address's own roof mesh. Seen from above, or from the side when `turn` is given. */
export default function RoofDrawing({model,turn,paint,active,pick,label}:{
  model:Mesh;turn?:number;paint?:(face:number)=>string;active?:number;pick?:(face:number)=>void;label:string;
}) {
  const {points,groups,catchment:{facets}}=model;
  const flat=turn==null;
  const loops=useMemo(()=>facetLoops(model),[model]);
  // Centre once and leave room for the whole turn, so the roof doesn't change size as it moves.
  const frame=useMemo(()=>{
    const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
    const [w,e,s,n]=[Math.min(...xs),Math.max(...xs),Math.min(...ys),Math.max(...ys)];
    const x=(w+e)/2,y=(s+n)/2;
    return {x,y,width:e-w,depth:n-s,top:Math.max(...points.map(p=>p[2])),reach:Math.max(...points.map(p=>Math.hypot(p[0]-x,p[1]-y)))};
  },[points]);
  const angle=(turn??0)*Math.PI/180,cos=Math.cos(angle),sin=Math.sin(angle);
  const away=(k:number)=>(points[k][0]-frame.x)*sin+(points[k][1]-frame.y)*cos;
  const spots=points.map(([x,y,z],k):Spot=>flat ? [x-frame.x,frame.y-y] :
    [(x-frame.x)*cos-(y-frame.y)*sin,-away(k)*tilt-z*rise]);
  const path=(loop:number[])=>"M"+loop.map(k=>spots[k].map(n=>n.toFixed(2)).join(" ")).join("L")+"Z";
  const far=(loop:number[])=>loop.reduce((sum,k)=>sum+away(k),0)/loop.length;
  const walls=flat ? [] : Array.from({length:Math.floor((groups.walls?.length??0)/3)},(_,i)=>groups.walls!.slice(3*i,3*i+3)).sort((a,b)=>far(b)-far(a));
  const order=facets.map((_,i)=>i);
  if (!flat) order.sort((a,b)=>far(loops[b].flat())-far(loops[a].flat()));
  const pad=Math.max(.6,frame.reach*.04);
  const box=flat ? [-frame.width/2-pad,-frame.depth/2-pad,frame.width+2*pad,frame.depth+2*pad] :
    [-frame.reach-pad,-frame.reach*tilt-frame.top*rise-pad,2*(frame.reach+pad),2*frame.reach*tilt+frame.top*rise+2*pad];
  const size=Math.max(box[2],box[3]);
  return <svg className={ui.roof} viewBox={box.map(n=>n.toFixed(2)).join(" ")} role="img" aria-label={label} data-pick={!!pick}>
    {walls.map(wall=><path key={wall.join()} d={path(wall)} fill="#dedcf0" stroke="#dedcf0" strokeWidth={size*.001}/>)}
    {order.map(i=><path key={i} d={loops[i].map(path).join("")} fillRule="evenodd" fill={paint ? paint(i) : clay(facets[i])}
      stroke="#ffffff" strokeWidth={size*.003} strokeLinejoin="round" onClick={pick && (()=>pick(i))}/>)}
    {active!=null && loops[active] && <path d={loops[active].map(path).join("")} fill="none" stroke="#1c1a45" strokeWidth={size*.009} strokeLinejoin="round" pointerEvents="none"/>}
    {flat && facets.map(({triangles,planM2},i)=>{
      if (planM2<size*size*.012) return null;
      // The largest triangle always sits inside its face. A bent face can have its centre outside.
      const area=([a,b,c]:number[])=>Math.abs((spots[b][0]-spots[a][0])*(spots[c][1]-spots[a][1])-(spots[c][0]-spots[a][0])*(spots[b][1]-spots[a][1]));
      const [widest]=triangles.map(t=>groups.roof.slice(3*t,3*t+3)).sort((a,b)=>area(b)-area(a));
      const [x,y]=[0,1].map(axis=>widest.reduce((sum,k)=>sum+spots[k][axis],0)/3);
      return <text key={i} x={x} y={y} fontSize={size*.042} textAnchor="middle" dominantBaseline="central" pointerEvents="none">{i+1}</text>;
    })}
  </svg>;
}

/** The home's roof on the masthead. Drag it, or use the buttons, to turn it. */
export function TurningRoof({model,name}:{model:Mesh;name:string}) {
  const [turn,setTurn]=useState(28);
  const from=useRef<{x:number;turn:number}>(undefined);
  function move(event:PointerEvent<HTMLDivElement>) {
    if (!from.current) return;
    const {width}=event.currentTarget.getBoundingClientRect();
    setTurn(from.current.turn-(event.clientX-from.current.x)/Math.max(width,1)*180);
  }
  const drop=()=>{from.current=undefined;};
  return <figure className={ui.turning+" su-screen"}>
    <div onPointerDown={event=>{
      if (event.button) return;
      from.current={x:event.clientX,turn};
      event.currentTarget.setPointerCapture(event.pointerId);
    }} onPointerMove={move} onPointerUp={drop} onPointerCancel={drop}>
      <RoofDrawing model={model} turn={turn} label={"The roof of "+name+" in "+model.catchment.facets.length+" faces"}/>
    </div>
    <figcaption>{model.profile==="estimated" ? "Drawn from addr’s model of this roof. Heights are estimates." :
      "Drawn from the roof outline. Its height and pitch are placeholders, not measurements."}
      <span><button type="button" aria-label="Turn the roof left" onClick={()=>setTurn(turn-30)}><RotateCcw size={19} aria-hidden/></button>
        <button type="button" aria-label="Turn the roof right" onClick={()=>setTurn(turn+30)}><RotateCw size={19} aria-hidden/></button></span></figcaption>
  </figure>;
}
