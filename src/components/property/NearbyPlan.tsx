import { useEffect, useId, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { ArrowUpRight } from "lucide-react";
import { changeQuery } from "@/lib/explorer/display";
import { backdropPath, nearbyFrame } from "@/lib/explorer/nearby";
import type { PropertyData } from "@/lib/explorer/types";
import { drainColours, drainKind, gapLabel, labelOf, recordOf, type DrainFeature } from "@/lib/stormwater-view";
import { pinPosition } from "@/lib/address-matches";
import { contextColour, contextItem, contextKey, contextMeasure, gapFor, labelFor, roadLabels, type VicmapFeature } from "@/lib/surroundings-view";
import { useDrainRecords } from "./useStormwater";
import { useSurroundings } from "./useSurroundings";
import { ContextControls } from "./Surroundings";
import { StormwaterOverview } from "./Stormwater";
import base from "./ServiceAreas.module.css";
import styles from "./Stormwater.module.css";

function useFrame() {
  const frame=useRef<HTMLDivElement>(null);
  const [size,setSize]=useState({width:0,height:0});
  useEffect(()=>{
    const el=frame.current;
    if(!el)return;
    const observer=new ResizeObserver(([{contentRect:{width,height}}])=>setSize({width,height}));
    observer.observe(el);
    return ()=>observer.disconnect();
  },[]);
  return {frame,...size};
}

/** The measurements and pin come from the same evidence as the full map. */
export default function NearbyPlan({data,mapUrl}:{data:PropertyData;mapUrl:string}) {
  const {address:pin,stormwater:summary,surroundings:context,pinCheck}=data;
  const {frame,width,height}=useFrame();
  const grid=useId();
  const {current,pending,error,stale,retry}=useDrainRecords(pin.uuid,summary);
  const query=useSearchParams();
  const surroundings=useSurroundings(pin.uuid,context,pinCheck,query);
  const radius=summary?.radiusM ?? context?.radiusM ?? 120;
  const outside=pinCheck?.relation==="outside";
  const showSite=!!pinCheck && (query.get("siteOutline") ?? (outside ? "1" : "0"))==="1";
  const {pin:origin,scale,site,project,nearest,other,expanded,interval}=nearbyFrame(data,showSite,radius,width,height);
  const sitePath=site.map(coordinates=>backdropPath({type:"Polygon",coordinates},project)).join("");
  const near=other && Math.hypot(other[0]-origin[0],other[1]-origin[1])<20;
  const edge=nearest && Math.hypot(nearest[0]-origin[0],nearest[1]-origin[1])>10;
  const params=new URLSearchParams(surroundings.params);
  const contextUrl=mapUrl+(showSite ? "&pinDistance=1" : "")+(params.size ? "&"+params : "");
  const planUrl=contextUrl+(summary ? "&stormwater=both" : "");
  const drawContext=(f:VicmapFeature)=>{
    const a=contextItem(f);
    const key=contextKey(a);
    const selected=a===surroundings.selected;
    const active=a.relation!=="nearby";
    const line=f.geometry.type==="LineString";
    const parcel=f.geometry.type==="MultiPolygon";
    const label=labelFor(a)+", "+gapFor(a);
    const stroke=line ? "#786991" : parcel ? "#447e6f" : "#a6875b";
    const fill=parcel ? active ? "#b3dcd0" : "#d6e5dc" : "#fbf6e7";
    return <path key={key} d={backdropPath(f.geometry,project)} fillRule="evenodd" data-context-shape={key}
      stroke={selected ? contextColour : stroke} strokeOpacity={selected || active ? 1 : .6}
      strokeWidth={selected ? 3.5 : active ? 2 : line ? 1.7 : 1} strokeDasharray={line && !selected ? "5 4" : undefined}
      fill={line ? "none" : selected ? "#f6cfe6" : fill} fillOpacity={active ? .88 : .7}
      onClick={()=>surroundings.select(selected ? undefined : key)}>
      <title>{label}</title>
    </path>;
  };
  const backdrop=surroundings.visible ?? [];
  const rows=current?.features ?? [];
  const obstacles=rows.flatMap(({geometry:g})=>{
    if(g.type==="Point")return [project(g.coordinates)];
    const line=g.coordinates.map(project);
    return line.slice(1).flatMap(([x,y],i)=>{
      const [a,b]=line[i];
      const count=Math.min(256,Math.max(1,Math.ceil(Math.hypot(x-a,y-b)/10)));
      return Array.from({length:count+1},(_,j)=>[a+(x-a)*j/count,b+(y-b)*j/count]);
    });
  });
  if(other)obstacles.push(other);
  const measurement=contextMeasure(pin,surroundings.selected);
  const end=measurement && project(measurement.end);
  const distance=end && Math.hypot(end[0]-origin[0],end[1]-origin[1]);
  const middle=end && distance && distance>105 ? [(end[0]+origin[0])/2,(end[1]+origin[1])/2] : undefined;
  const showLabel=middle && !obstacles.some(([x,y])=>Math.abs(x-middle[0])<43 && Math.abs(y-middle[1])<17);
  if(end)obstacles.push(end);
  if(middle && showLabel)obstacles.push([middle[0]-23,middle[1]],middle,[middle[0]+23,middle[1]]);
  const labels=roadLabels(backdrop,project,width,height,obstacles,pin.street,origin);
  const draw=(f:DrainFeature)=>{
    const a=recordOf(f),g=f.geometry;
    const label=labelOf(a)+", "+gapLabel(a.distanceM)+" from pin";
    const link=planUrl+"&"+new URLSearchParams({drain:a.key,drainVersion:current!.stormwater.version});
    // The accessible Map link provides the full keyboard picker in distance
    // order. Do not make a keyboard user tab through hundreds of SVG links.
    return <a key={a.key} href={link} tabIndex={-1} aria-label={label} data-drain-shape={a.key}>
      <title>{label}</title>
      {g.type==="Point" ? <g transform={"translate("+project(g.coordinates)+")"}>
        <circle r="10" fill="transparent"/>
        <circle r={rows.length>90 ? 3.8 : 5.3} stroke={drainColours.rim} strokeWidth="1.6" fill={drainColours.pits}/>
      </g> : <g fill="none" strokeLinejoin="round">
        <polyline points={g.coordinates.map(project).join(" ")} stroke="transparent" strokeWidth="12"/>
        <polyline points={g.coordinates.map(project).join(" ")} stroke={drainColours.pipes} strokeWidth="2.7"/>
      </g>}
    </a>;
  };
  return <>
    <div className={styles.column}>
      {pinCheck && <section className={base.explore+" "+styles.site} data-plan-site="" aria-label="Registered site">
        <label>
          <input type="checkbox" checked={showSite}
            onChange={()=>changeQuery({siteOutline:showSite ? "0" : "1"},true)}/>
          <i aria-hidden/>Registered site outline
        </label>
        <span>{pinPosition(pinCheck)}</span>
        {expanded && <small>View fitted to the site. Search radius stays at {radius} m.</small>}
        {near && <small>Both pins overlap at this scale.</small>}
      </section>}
      {summary && <StormwaterOverview data={summary} mapUrl={contextUrl} primary/>}
      {context && <section className={base.explore+" "+styles.context} data-surroundings="" aria-label="Nearby parcels and roads">
        <h2>Parcels and roads</h2>
        <ContextControls control={surroundings} id={pin.id} planUrl={planUrl}/>
      </section>}
    </div>
    <div className={"ex-blank "+styles.plan} ref={frame} data-drain-plan="">
    {width>0 && <>
      <svg width={width} height={height} viewBox={[-width/2,-height/2,width,height].join(" ")}
        role="group" aria-label={"Nearby records, north up. Dashed circle "+radius+" m from the address pin."}>
        <defs>
          <pattern id={grid} x={origin[0]} y={origin[1]} width={scale*interval} height={scale*interval} patternUnits="userSpaceOnUse">
            <path d={"M0 "+scale*interval+"V0H"+scale*interval} stroke="#385651" opacity=".17" fill="none"/>
          </pattern>
        </defs>
        <rect x={-width/2} y={-height/2} width={width} height={height} fill={"url(#"+grid+")"}/>
        {backdrop.filter(f=>f.geometry.type==="MultiPolygon").map(drawContext)}
        {backdrop.filter(f=>f.geometry.type==="Polygon").map(drawContext)}
        {backdrop.filter(f=>f.geometry.type==="LineString").map(drawContext)}
        <circle data-search-radius={radius} cx={origin[0]} cy={origin[1]} r={radius*scale} pointerEvents="none" fill="#f9ffff" fillOpacity=".18" stroke="#516881" strokeDasharray="5 4" strokeWidth="1.5"/>
        {sitePath && <g data-site-outline="" pointerEvents="none" strokeLinejoin="round" fillRule="evenodd">
          <path d={sitePath} stroke="white" strokeWidth="4.5" fill="#12559d15"/>
          <path d={sitePath} stroke="#17539a" strokeWidth="2.5" strokeDasharray="6 3" fill="none"/>
          {nearest && edge && <g stroke="#17539a">
            <line x1={origin[0]} y1={origin[1]} x2={nearest[0]} y2={nearest[1]} stroke="white" strokeWidth="3"/>
            <line x1={origin[0]} y1={origin[1]} x2={nearest[0]} y2={nearest[1]} strokeDasharray="3 3" strokeWidth="1.8"/>
            <circle cx={nearest[0]} cy={nearest[1]} r="3.5" strokeWidth="2" fill="white"/>
          </g>}
        </g>}
        {measurement && end && distance!=null && distance>12 && <g data-vicmap-plan-distance="" pointerEvents="none">
          <line x1={origin[0]} y1={origin[1]} x2={end[0]} y2={end[1]} stroke="white" strokeWidth="4"/>
          <line x1={origin[0]} y1={origin[1]} x2={end[0]} y2={end[1]} stroke={contextColour} strokeWidth="2" strokeDasharray="5 3"/>
          <circle cx={end[0]} cy={end[1]} r="4.5" fill="white" stroke={contextColour} strokeWidth="2"/>
          {middle && showLabel && <g transform={"translate("+middle+")"}>
            <rect x="-32" y="-11" width="64" height="22" rx="6" fill="white" stroke={contextColour}/>
            <text y="4" textAnchor="middle" fill="#85115b" fontSize="12" fontWeight="600">{measurement.label}</text>
          </g>}
        </g>}
        <g className={styles.roadNames} pointerEvents="none">
          {labels.map(({name,x,y,angle})=><text key={name} data-road-label={name}
            transform={"translate("+x+" "+y+") rotate("+angle+")"}>{name}</text>)}
        </g>
        {rows.filter(f=>drainKind(recordOf(f))==="pipes").map(draw)}
        {rows.filter(f=>drainKind(recordOf(f))==="pits").map(draw)}
        {other && <g transform={"translate("+other+")"} data-comparison-pin="" pointerEvents="none">
          <circle r={near ? 12 : 7} fill="#17539a" stroke="white" strokeWidth="2.5"/>
          <text x={other[0]>0 ? -17 : 17} y={4} textAnchor={other[0]>0 ? "end" : "start"}
            fill="#124989" stroke="white" strokeWidth="4" paintOrder="stroke" strokeLinejoin="round"
            fontWeight="620" fontSize="12">Vicmap pin</text>
        </g>}
        <g data-address-pin="" transform={"translate("+origin+")"} pointerEvents="none">
          <circle r="13" fill="#b4282033"/>
          <circle r="7" fill="#c83629" stroke="white" strokeWidth="2.5"/>
        </g>
        <g transform={"translate("+(17-width/2)+","+(height/2-15)+")"}>
          <path d={"M0 -5V0H"+scale*interval+"V-5"} fill="none" stroke="#203638" strokeWidth="2"/>
          <text y="-9" fill="#203638" fontSize="12">{interval} m</text>
        </g>
      </svg>
      <div className={styles.heading}><i/>Address pin <b/>{radius} m radius</div>
      <div className={styles.north} aria-hidden>N<svg width="17" height="21" viewBox="0 0 16 20">
        <path d="M8 1 L15 18 L8 15 L1 18 Z" fill="white" stroke="currentColor" strokeWidth="1.2"/>
        <path d="M8 1 L8 15 L1 18 Z" fill="currentColor"/>
      </svg></div>
      <a className={styles.open} href={planUrl}>Open map <ArrowUpRight size={15} aria-hidden/></a>
    </>}
    {pending && <p role="status">Loading stormwater plan…</p>}
    {error && <p role="status">Stormwater plan unavailable. <button type="button" onClick={retry}>Retry</button></p>}
    {stale && <p role="status">Stormwater records changed. <button type="button" onClick={()=>window.location.reload()}>Reload property</button></p>}
    </div>
  </>;
}
