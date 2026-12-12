import { useId, useMemo, useState } from "react";
import { Crosshair } from "lucide-react";
import { outlines } from "@/lib/explorer/geometry";
import { format } from "@/lib/explorer/display";
import type { PropertyData } from "@/lib/explorer/types";
import { cartography, label, pathOf } from "@/lib/scenarios/cartography";
import type { ScenarioReport, StudyResult } from "@/lib/scenarios/types";
import Plan from "./Plan";
import styles from "./scenarios.module.css";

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

export default function ScenarioMap({data,report,showPlanning,showWater}:{
  data:PropertyData; report:ScenarioReport; showPlanning:boolean; showWater:boolean;
}) {
  const id=useId().replaceAll(":","");
  const {planning,result}=report;
  const grid=result?.grid;
  const cart=useMemo(()=>result && cartography(result),[result]);
  const [picked,setPicked]=useState<number>();
  const [visible,setVisible]=useState(true);
  const lots=data.items.filter(i=>i.group==="lot");
  const boundary=lots.map(i=>pathOf(i.rings)).join("");
  const modelled=data.items.some(i=>i.kind==="primary");
  const roofs=data.items.filter(i=>modelled ? ["primary","structure"].includes(i.kind) : i.kind==="building");
  const trees=report.input.scenario!=="flood" && report.input.trees;
  const showValues=report.input.scenario!=="flood" || showWater;
  const value=picked==null ? null : grid?.values[picked];
  const depthLabel=result?.scenario==="flood";
  const drawing=<g data-scenario={report.input.scenario}>
    <defs>
      <clipPath id={id+"-lot"}><path d={boundary} clipRule="evenodd"/></clipPath>
      <pattern id={id+"-hatch"} patternUnits="userSpaceOnUse" width="1.45" height="1.45">
        <path d="M0 0L1.45 1.45" stroke="#ff8bba" strokeWidth=".26" strokeLinecap="square"/>
      </pattern>
    </defs>
    <path d={boundary} fill="#13364b" fillOpacity=".28" fillRule="evenodd" stroke="#07192c" strokeWidth={5} vectorEffect="non-scaling-stroke"/>
    <g clipPath={"url(#"+id+"-lot)"} data-grid-layer="" opacity={showValues ? 1 : 0}>
      {cart?.paths.map(({fill,d},i)=>d && <path key={fill} d={d} fill={fill} stroke={fill} strokeWidth=".025"
        opacity={i===0 && depthLabel ? .24 : .84}/>)}
      {result && <Arrows result={result}/>}
    </g>
    {trees && data.items.filter(i=>i.kind==="tree" && i.height).map(i=>
      <path key={i.key} d={pathOf(i.rings)} fill="none" stroke="#ceffb2" strokeWidth={1.4} strokeDasharray="4 3"
        vectorEffect="non-scaling-stroke"/>)}
    {roofs.map(i=><path key={i.key} d={pathOf(i.rings)} fill="#102131" fillRule="evenodd" fillOpacity={depthLabel ? .12 : .25}
      stroke="white" strokeOpacity=".82" strokeWidth={1.7} vectorEffect="non-scaling-stroke"/>)}
    {showPlanning && planning?.controls.flatMap(({geometry})=>outlines(geometry,data.address)).map((rings,i)=>
      <path key={i} data-control="" d={pathOf(rings)} fill={"url(#"+id+"-hatch)"} fillRule="evenodd" stroke="#ff76a9"
        strokeWidth={2.5} vectorEffect="non-scaling-stroke"/>)}
    <path d={boundary} fill="transparent" fillRule="evenodd" stroke="#fff" strokeWidth={2.7} vectorEffect="non-scaling-stroke"
      style={{cursor:grid && showValues ? "crosshair" : undefined}}
      onClick={event=>{
        const matrix=event.currentTarget.getScreenCTM();
        if (!grid || !matrix || !showValues) return;
        const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse());
        const x=Math.floor((p.x-grid.west)/grid.step), y=Math.floor((grid.north-p.y)/grid.step);
        setPicked(x>=0 && x<grid.cols && y>=0 && y<grid.rows ? x+y*grid.cols : undefined);
      }}/>
    {grid && picked!=null && showValues && <circle cx={grid.west+(picked%grid.cols+.5)*grid.step}
      cy={grid.north-(Math.floor(picked/grid.cols)+.5)*grid.step} r={.48*grid.step} fill="#0c2133"
      stroke="white" strokeWidth={2} vectorEffect="non-scaling-stroke" pointerEvents="none"/>}
  </g>;
  const description="North-up "+report.input.scenario+" scenario. "+(showPlanning && planning?.controls.length ? "Pink hatching marks planning controls." : "");
  return <div className={styles.map}>
    <Plan data={data} layer="elevation" cover={false} onSelect={()=>{}} profilePoint={0} overlay={{drawing,visible,onToggle:()=>setVisible(v=>!v),
      description:visible ? description : "North-up background. Scenario overlay hidden."}}/>
    <div className={styles.legend}>
      {!visible ? <span>Overlay hidden</span> : <>
      {!result && !planning?.controls.length && <span>Lot outline only</span>}
      {result && !showValues && !showPlanning && <span>Water and planning layers hidden</span>}
      {result && cart && showValues && <div className={styles.ramp}>
        <span>{depthLabel ? "Dry" : result.scenario==="heat" ? "Shade" : "Screened"}</span>
        <span className={styles.colours}>{cart.colours.map(c=><i key={c} style={{background:c}}/>)}</span>
        <span>{depthLabel ? format(cart.max,"m") : result.scenario==="heat" ? "Full sun" : "Open"}</span>
      </div>}
      {showPlanning && !!planning?.controls.length && <span className={styles.key}><i/>Planning control</span>}
      {result && showValues && <output aria-live="polite"><Crosshair size={14}/>
        {picked==null ? "Tap the lot" : value==null ? "Outside sample" : label(result,value)}</output>}
      </>}
    </div>
  </div>;
}
