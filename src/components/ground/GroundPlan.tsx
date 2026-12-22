import { useId } from "react";
import type { Geometry, Position } from "geojson";
import type { SiteElevation } from "@/lib/elevation";
import { localMercator } from "@/lib/local-mercator";
import { directionArrows, lonLat, markName, stopName } from "@/lib/ground/view";
import { nice } from "@/lib/explorer/display";
import { usePlotWidth } from "./SectionProfile";
import type { GroundControl } from "./useGround";

type Pixel=[number,number];
function lines(g:Geometry):Position[][] {
  switch(g.type) {
    case "LineString":return [g.coordinates];
    case "Polygon":return g.coordinates;
    case "MultiPolygon":return g.coordinates.flat();
    default:return [];
  }
}

export default function GroundPlan({control,elevation}:{control:GroundControl;elevation?:SiteElevation}) {
  const {options,data,features,sample,entry,set}=control;
  const {ref,width}=usePlotWidth(510);
  const id=useId();
  if(!data || !features)return null;
  const {features:all}=features;
  const section=options.section && data.section || undefined;
  const flow=options.runoff && data.runoff || undefined;
  const lot=data.features.find(f=>f.kind==="lot");
  if(!lot || !control.bounds)return null;
  const [lon,lat]=lines(lot.geometry)[0][0];
  const {project}=localMercator(data.runoff?.grid?.origin ?? {lon,lat});
  const [west,south,east,north]=control.bounds;
  const [left,bottom]=project(west,south),[right,top]=project(east,north);
  const height=Math.round(Math.max(254, Math.min(width*(width<420 ? .93 : 1.03),535)));
  const inset=width<420 ? 34 : 53;
  const scale=Math.min((width-inset*2)/(right-left),(height-inset*2)/(top-bottom));
  const xy=(east:number,north:number):Pixel=>[width/2+(east-(right+left)/2)*scale,height/2-(north-(top+bottom)/2)*scale];
  const px=([x,y]:Position)=>xy(...project(x,y));
  const path=(points:Position[])=>"M"+points.map(p=>px(p).map(v=>v.toFixed(2)).join(",")).join("L");
  const draw=(g:Geometry)=>lines(g).map(l=>path(l)+(g.type==="LineString" ? "" : "Z")).join("");
  const bar=[1,2,5,10,20,50,100].filter(n=>n*scale<width*.22).at(-1) ?? 1;
  const step=bar*scale;
  const current=section && px(lonLat(section.samples[sample]));
  const side=data.frontages.find(f=>f.number===data.frontage);
  const last=section && px(lonLat(section.samples.at(-1)!));
  const from=section && px(lonLat(section.samples[0]));
  const selected=flow && entry;
  const point=section?.samples[sample];
  function focus(selector:string) {
    const target=ref.current?.closest(".gs-panel")?.querySelector<HTMLElement>(selector);
    target?.scrollIntoView({block:"center"});
    target?.focus({preventScroll:true});
  }
  const solid=all.filter(f=>["lot","building","strip","crossing","path","front","trail","road"].includes(f.properties?.kind));
  const projected=section?.samples.map(p=>px(lonLat(p)));
  return <div className="gs-plan" ref={ref}>
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} role="img" aria-label="North-up plan of the registered lot, section and selected terrain paths">
      <defs>
        <pattern patternUnits="userSpaceOnUse" id={id+"-grid"} width={step} height={step}>
          <path d={`M0 ${step}V0H${step}`} fill="none" stroke="#d6e4de" strokeWidth="1.25"/>
        </pattern>
        <pattern id={id+"-roof"} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(38)">
          <rect width="6" height="6" fill="#dce5eb"/>
          <path d="M0 0V6" stroke="#a7b9c3" strokeWidth="1.3"/>
        </pattern>
        <marker id={id+"-arrow"} markerUnits="userSpaceOnUse" orient="auto" markerWidth="10" markerHeight="10" refX="8" refY="5">
          <path d="M0 1L9 5L0 9Z" fill="#0367bf"/>
        </marker>
      </defs>
      <rect width={width} height={height} fill={`url(#${id}-grid)`}/>
      {solid.map(({geometry,properties},i)=><path key={i} d={draw(geometry)} data-kind={properties?.kind} fillRule="evenodd"
        fill={properties?.kind==="building" ? `url(#${id}-roof)` : "none"}><title>{markName(properties?.kind)}</title></path>)}
      {elevation?.version===data.elevationVersion && elevation.contours.map(({z,lines})=>
        <path key={z} d={lines.map(path).join("")} stroke="#699f90" strokeWidth="1" strokeOpacity=".48" fill="none"><title>{z} m AHD</title></path>)}
      {flow && all.map(({geometry,properties:p},i)=>(p?.kind==="source" || p?.kind==="upstream") &&
        <path key={i} data-flow={p.kind} fill={p.kind==="upstream" ? "#00815a" : entry?.id===p.id ? "#087bcd" : "#40a4da"}
          fillOpacity={entry?.id===p.id ? .59 : .32}
          d={draw(geometry)} className="gs-hit" onClick={()=>set({entry:p.id})}/>)}
      <path d={draw(lot.geometry)} stroke="#234e4b" fill="none" strokeWidth="2.2"/>
      {flow && all.map(({geometry,properties:p},i)=>p?.kind==="cutoff" &&
        <path key={i} stroke="#b34500" strokeWidth="3.4" d={draw(geometry)} className="gs-hit" onClick={()=>set({entry:p.id})}/>)}
      {flow && flow.entries.map(e=>e.trace && e.id!==entry?.id &&
        <g key={e.id} onClick={()=>set({entry:e.id})} className="gs-hit">
          <path d={path(e.trace.coordinates)} fill="none" stroke="#1884c9" opacity=".72" strokeWidth="1.6"/>
          <path d={path(e.trace.coordinates)} fill="none" stroke="transparent" strokeWidth={9}/>
        </g>)}
      {flow && flow.entries.map(e=>{
        const [x,y]=px(lonLat(e.entry));
        return <g key={e.id} onClick={()=>set({entry:e.id})} className="gs-hit">
          <circle cx={x} cy={y} r="7" fill="transparent"/>
          <circle cx={x} cy={y} r="3.15" fill="#0875c3" stroke="white" strokeWidth="1.2"/>
        </g>;
      })}
      {selected && <g pointerEvents="none">
        {selected.trace && <>
          <path d={path(selected.trace.coordinates)} fill="none" stroke="#fff" strokeWidth="6.6" strokeLinejoin="round"/>
          <path d={path(selected.trace.coordinates)} fill="none" stroke="#0367bf" strokeWidth="3.6" strokeLinejoin="round" markerEnd={`url(#${id}-arrow)`}/>
          <path d={directionArrows(selected.trace.coordinates.map(px))} fill="none" stroke="#073f79" strokeWidth="2.5" strokeLinecap="round"/>
        </>}
        <circle cx={px(lonLat(selected.entry))[0]} cy={px(lonLat(selected.entry))[1]} r="6" fill="#035fae" stroke="#fff" strokeWidth="2.4"/>
      </g>}
      {section && from && last && current && projected && <>
        <path d={`M${from}L${last}`} stroke="white" strokeWidth="5.6"/>
        <path d={`M${from}L${last}`} stroke="#193e45" strokeWidth="2.6"/>
        {section.marks.map((m,i)=><circle key={i} cx={projected[m.sample][0]} cy={projected[m.sample][1]} r={4}
          fill="#193e45" stroke="white" strokeWidth="1.5"/>)}
        {section.start==="road" && side && <g transform={`translate(${from}) rotate(${Math.atan2(last[1]-from[1],last[0]-from[0])*180/Math.PI})`}>
          <g transform={`translate(-16 0) rotate(${last[1]>from[1] ? -90 : 90})`}>
            <text textAnchor="middle" dy=".32em" className="gs-road-label">{nice(side.name)}</text>
          </g>
        </g>}
        <circle cx={current[0]} cy={current[1]} r="12" fill="#cb531d" fillOpacity=".18"/>
        <circle cx={current[0]} cy={current[1]} r="6.5" fill="#ba4918" stroke="white" strokeWidth="2.6"/>
        <path className="gs-hit" d={`M${from}L${last}`} stroke="transparent" strokeWidth="17" onClick={e=>{
          const screen=e.currentTarget.getScreenCTM();
          if(!screen)return;
          const {x,y}=new DOMPoint(e.clientX,e.clientY).matrixTransform(screen.inverse());
          const distance=(i:number)=>Math.hypot(projected[i][0]-x,projected[i][1]-y);
          set({groundSample:projected.reduce((best,_,i)=>distance(i)<distance(best) ? i : best,0)});
        }}/>
      </>}
      <g transform={`translate(${width-23},22)`} fill="#254748" pointerEvents="none">
        <text textAnchor="middle" style={{fontWeight:700}}>N</text>
        <path d="M0 5L6 22L0 18L-6 22Z"/>
      </g>
      <g transform={`translate(15,${height-15})`} fill="#234245" pointerEvents="none">
        <path d={`M0 -5V0H${step}V-5`} stroke="#234245" fill="none" strokeWidth="1.8"/>
        <text x={step/2} y={-8} textAnchor="middle">{bar} m</text>
      </g>
    </svg>
    <div className="gs-links" data-combined={!!(section && selected)}>
      {point && <button type="button" onClick={()=>focus(".gs-chart [role=slider]")}>
        <i data-kind="cursor"/>{point.distanceM.toFixed(1)} m · {point.groundAhd==null ? "No height" : point.groundAhd.toFixed(1)+" m AHD"}
      </button>}
      {selected && <button type="button" onClick={()=>focus(".gs-select select")}>
        <i data-kind="route"/>Path {flow.entries.indexOf(selected)+1} · {selected.litres.toLocaleString("en-AU",{maximumFractionDigits:1})} L · {stopName(selected.stop)}
      </button>}
    </div>
    <div className="gs-key">
      <span><i data-kind="lot"/>Lot</span>{data.hasFootprint && <span><i data-kind="building"/>Building</span>}
      {section && <>
        {["strip","path","crossing","trail"].map(k=>solid.some(f=>f.properties?.kind===k) &&
          <span key={k}><i data-kind={k}/>{markName(k)}</span>)}
        <span><i data-kind="cursor"/>Section point</span>
      </>}
      {flow && flow.entries.length>0 && <><span><i data-kind="source"/>Contributing ground</span>{!!flow.upstream?.additionalCells && <span><i data-kind="upstream"/>Additional ground</span>}<span><i data-kind="route"/>Downhill paths</span>
        {flow.entries.some(e=>e.atEdge) && <span><i data-kind="cutoff"/>Window edge</span>}</>}
    </div>
    <p className="gs-note">{section && "Select a point on the line or chart."} {flow && (flow.entries.length>0 ?
      "Choose a blue path to follow it into the lot." : "No exterior path enters the lot in this grid.")}</p>
  </div>;
}
