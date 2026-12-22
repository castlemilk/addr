import { useId, useMemo, useState } from "react";
import { Crosshair } from "lucide-react";
import { outlines } from "@/lib/explorer/geometry";
import { format } from "@/lib/explorer/display";
import type { PropertyData } from "@/lib/explorer/types";
import type { SiteGeometry } from "@/lib/sites/types";
import { cartography, daylightGrid, daylightMeasure, gridIndex, plantingChange, label, pathOf, type DaylightLayer } from "@/lib/scenarios/cartography";
import type { ScenarioReport, StudyResult } from "@/lib/scenarios/types";
import Plan from "./Plan";
import styles from "./scenarios.module.css";
import { cellPoint } from "@/lib/scenarios/planting";
import type { Trial } from "./TreeTrial";
import ui from "./tree-trial.module.css";

function Arrows({result}:{result:StudyResult}) {
  if (result.scenario!=="wind") return null;
  const {cols,rows,step,north,west,values}=result.grid;
  const arrows=[];
  for (let y=2;y<rows;y+=5) for (let x=2;x<cols;x+=5) {
    const value=values[y*cols+x];
    if (value==null) continue;
    const tx=west+(x+.5)*step,ty=north-(y+.5)*step;
    arrows.push(<path key={y*cols+x} transform={"translate("+tx+","+ty+") rotate("+(-result.bearing)+") scale("+step+")"}
      d="M0 1.25 V-1.25 M-.56 -.56 L0 -1.25 L.56 -.56" strokeWidth=".21" strokeLinecap="round"
      stroke={value>55 ? "#0b3456" : "white"} opacity=".84" fill="none"/>);
  }
  return arrows;
}

export type MapVisibility={
  water:boolean; planning:boolean; study:boolean; footprint:boolean;
};
export type FloodShapes = {studyM2?:number|null; study?:SiteGeometry; footprint?:SiteGeometry};

export default function ScenarioMap({data,report,visibility,shapes,hours,trial,caption}:{
  data:PropertyData; trial:Trial; caption:string; report:ScenarioReport; visibility:MapVisibility; shapes?:FloodShapes; hours?:DaylightLayer;
}) {
  const id=useId().replaceAll(":","");
  const {planning,result,canopy}=report;
  const {view,setView}=trial;
  const impact=hours ? undefined : canopy?.impact;
  const mode=impact && !trial.action ? view : "planted";
  const change=mode==="change";
  const shown=useMemo(()=>{
    if (!result || !impact || mode==="planted") return result;
    if (mode==="retained") return {...result,grid:impact.retainedGrid};
    const values=plantingChange(result,impact.retainedGrid);
    return {...result,grid:{...result.grid,values}};
  },[impact,result,mode]);
  const grid=hours ? daylightGrid(hours) : shown?.grid;
  const cart=useMemo(()=>shown && cartography(shown,hours,change),[shown,hours,change]);
  const showPlanning=visibility.planning && !!planning?.controls.length;
  const study=visibility.study && shapes?.study;
  const footprint=visibility.footprint && shapes?.footprint;
  const [picked,setPicked]=useState<number>();
  const [overlay,setVisible]=useState(true);
  const visible=!!trial.action || overlay;
  const lots=data.items.filter(i=>i.group==="lot");
  const boundary=lots.map(i=>pathOf(i.rings)).join("");
  const modelled=data.items.some(i=>i.kind==="primary");
  const roofs=data.items.filter(i=>modelled ? ["primary","structure"].includes(i.kind) : i.kind==="building");
  const trees=report.input.scenario!=="flood" && ((hours && hours.kind!=="directSun") || report.input.trees);
  const showValues=report.input.scenario!=="flood" || visibility.water;
  const value=picked==null ? null : grid?.values[picked];
  const depthLabel=result?.scenario==="flood";
  const drawing=(scale:number)=><g data-scenario={report.input.scenario}>
    <defs>
      <clipPath id={id+"-lot"}><path d={boundary} clipRule="evenodd"/></clipPath>
      <pattern id={id+"-hatch"} patternUnits="userSpaceOnUse" width="1.45" height="1.45">
        <path d="M0 0L1.45 1.45" stroke="#ff8bba" strokeWidth=".26" strokeLinecap="square"/>
      </pattern>
    </defs>
    <path d={boundary} fill="#13364b" fillOpacity=".28" fillRule="evenodd" stroke="#07192c" strokeWidth={5} vectorEffect="non-scaling-stroke"/>
    <g clipPath={"url(#"+id+"-lot)"} data-grid-layer="" opacity={showValues ? 1 : 0}>
      {cart?.paths.map(({fill,d},i)=>d && <path key={fill} d={d} fill={fill} stroke={fill} strokeWidth=".025"
        opacity={i===0 && (depthLabel || change) ? .24 : .84}/>)}
      {shown && !change && <Arrows result={shown}/>}
    </g>
    {trees && !change && data.items.filter(i=>i.kind==="tree" && i.height).map(i=>
      <path key={i.key} d={pathOf(i.rings)} fill="none" stroke="#ceffb2" strokeWidth={1.4} strokeDasharray="4 3"
        vectorEffect="non-scaling-stroke"/>)}
    {!shapes && roofs.map(i=><path key={i.key} d={pathOf(i.rings)} fill="#102131" fillRule="evenodd" fillOpacity={depthLabel ? .12 : .25}
      stroke="white" strokeOpacity=".82" strokeWidth={1.7} vectorEffect="non-scaling-stroke"/>)}
    {study && outlines(study,data.address).map((rings,i)=>
      <path key={i} data-extent="" d={pathOf(rings)} fill="#1a92e6" fillOpacity=".36" fillRule="evenodd"
        stroke="#95f1ff" strokeWidth={2.6} vectorEffect="non-scaling-stroke"/>)}
    {showPlanning && planning?.controls.flatMap(({geometry})=>outlines(geometry,data.address)).map((rings,i)=>
      <path key={i} data-control="" d={pathOf(rings)} fill={"url(#"+id+"-hatch)"} fillRule="evenodd" stroke="#ff76a9"
        strokeWidth={2.5} vectorEffect="non-scaling-stroke"/>)}
    {footprint && outlines(footprint,data.address).map((rings,i)=>
      <path key={i} data-supported-building="" d={pathOf(rings)} fill="none" fillRule="evenodd"
        stroke="#fff5c8" strokeWidth={2.5} strokeDasharray="6 3" vectorEffect="non-scaling-stroke"/>)}
    <path d={boundary} fill="none" stroke="#fff" strokeWidth={2.7} vectorEffect="non-scaling-stroke"/>
    <path d={trial.action ? "M-1000 -1000h2000v2000h-2000Z" : boundary}
      fill="transparent" fillRule="evenodd" data-scenario-pick=""
      style={{cursor:grid && showValues ? "crosshair" : undefined}}
      onClick={event=>{
        const matrix=event.currentTarget.getScreenCTM();
        if (!grid || !matrix || !showValues) return;
        const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse());
        const index=gridIndex(grid,p.x,p.y);
        if (trial.action) {
          setPicked(undefined);
          setVisible(true);
          trial.pick(index);
        } else setPicked(index);
      }}/>
    {trees && grid && mode!=="retained" && canopy?.planted.map((t,i)=>{
      const [x,y]=cellPoint(grid,t.cell);
      const active=trial.open && trial.selected===i;
      const outline=active ? "#fff497" : "white";
      return <g key={t.cell} data-trial-tree={i} transform={"translate("+x+","+y+") scale(1,-1)"}
        pointerEvents="none">
        <circle r={t.diameterM/2} stroke="#092c33" strokeWidth={4} vectorEffect="non-scaling-stroke" fill="#41c494" fillOpacity={change ? .08 : .3}/>
        <circle r={t.diameterM/2} stroke={outline} strokeWidth={2} vectorEffect="non-scaling-stroke" fill="none"/>
        <g transform={"scale("+1/scale+")"} pointerEvents={trial.action ? "none" : "all"}
          style={{cursor:"pointer"}} onClick={()=>trial.show(i)}>
          <path d="M0 0V-16" stroke="#092c33" strokeWidth={3}/>
          <circle r={3} fill="#092c33" stroke={outline} strokeWidth={1.5}/>
          <circle cy={-20} r={10} fill="#092c33" stroke={outline} strokeWidth={1.5}/>
          <text fontSize={13} fontWeight={700} textAnchor="middle" y={-15.5} fill="white">{i+1}</text>
          <circle cy={-20} r={15} fill="transparent"/>
        </g>
      </g>;
    })}
    {grid && picked!=null && showValues && <circle cx={grid.west+(picked%grid.cols+.5)*grid.step}
      cy={grid.north-(Math.floor(picked/grid.cols)+.5)*grid.step} r={.48*grid.step} fill="#0c2133"
      stroke="white" strokeWidth={2} vectorEffect="non-scaling-stroke" pointerEvents="none"/>}
  </g>;
  const description=["North-up "+report.input.scenario+" scenario.",
    impact && (change ? "Change from existing to proposed trees." : mode==="retained" ? "Existing trees." : "With proposed trees."),
    showPlanning && "Pink hatching marks planning controls.",
    study && "Blue marks the study extent.",footprint && "A dashed line marks the supported building footprint.",
    hours && daylightMeasure(hours.kind)+" in hours."].filter(Boolean).join(" ");
  return <div id="scenario-map" className={styles.map}>
    <Plan data={data} layer="elevation" cover={false} onSelect={()=>{}} profilePoint={0} overlay={{drawing,visible,onToggle:()=>{trial.stop();setVisible(!visible);},
      description:visible ? description : "North-up background. Scenario overlay hidden."}}/>
    {trial.action ? <div className={ui.prompt}>
      <span>{trial.action==="new" ? "Place a tree" : "Move tree "+(trial.selected+1)} · Tap open ground</span>
      <button type="button" onClick={trial.stop}>Cancel</button>
      {trial.failure && <p role="alert">{trial.failure}</p>}
    </div> : impact && <div className={ui.impact} data-planting-impact={mode}>
      <div aria-live="polite">
        <strong>{impact.newShadeM2!=null ? format(impact.newShadeM2,"m²",0)+" of new shade" :
          format(impact.screenedPoints,"",2)+" percentage points less open"}</strong>
        <small>{caption} · {format(impact.retainedPercent,"%")} → {format(impact.plantedPercent,"%")}</small>
      </div>
      <div className="ex-switch" role="group" aria-label="Planting comparison">
        {([["retained","Existing"],["planted","Proposed"],["change","Change"]] as const).map(([key,text])=>
          <button key={key} aria-pressed={mode===key} onClick={()=>{setView(key);setVisible(true);}}>{text}</button>)}
      </div>
    </div>}
    <div className={styles.legend}>
      {!visible ? <span>Overlay hidden</span> : <>
      {(!result || !showValues) && !showPlanning && !study && !footprint && <span>Lot outline only</span>}
      {result && cart && showValues && <div className={styles.ramp}>
        <span>{change ? "Unchanged" : hours ? "0 h" : depthLabel ? "Dry" : result.scenario==="heat" ? "Shade" : "Screened"}</span>
        <span className={styles.colours}>{cart.colours.map(c=><i key={c} style={{background:c}}/>)}</span>
        <span>{change ? (result.scenario==="heat" ? "New shade" : "100 pp screened") : hours ? "9 h "+daylightMeasure(hours.kind) : depthLabel ? format(cart.max,"m") : result.scenario==="heat" ? "Full sun" : "Open"}</span>
      </div>}
      {showPlanning && <span className={styles.key}><i/>Planning control</span>}
      {study && <span className={styles.key}><i className={styles.studyKey}/>1% AEP study</span>}
      {footprint && <span className={styles.key}><i className={styles.footprintKey}/>Building</span>}
      {result && showValues && <output aria-live="polite"><Crosshair size={14}/>
        {picked==null ? "Tap the lot" : value==null ? "Outside sample" :
          change ? result.scenario==="heat" ? value ? "New shade" : "Unchanged" : format(value," pp",2)+" screened" :
          label(result,value,hours)}</output>}
      </>}
    </div>
  </div>;
}
