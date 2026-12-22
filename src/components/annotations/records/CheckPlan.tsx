"use client";

import { useMemo, useState, type MouseEvent } from "react";
import { Check, Focus, LocateFixed, Minus, MousePointer2, Pentagon, Plus, Redo, Spline, Trash2, Undo2, X } from "lucide-react";
import { makeGeometry, removeVertex, replaceVertex, vertices, type Geometry, type Position } from "../../../lib/annotations/model";
import { localMercator } from "../../../lib/local-mercator";
import { distanceLabel, modelEntries, nearestEntry, waterEntry } from "../../../lib/records/locations";
import { fit, svgPoint, useCheckViewport } from "./useCheckViewport";
import type { PropertyRecord, Reading } from "../../../lib/records/types";

type Project = (p:Position)=>Position;
type Draw = "point" | "line" | "polygon";
const shapeButtons = [["point","Point",LocateFixed],["line","Line",Spline],["polygon","Outline",Pentagon]] as const;

function Shape({geometry,project,style}:{geometry:Geometry;project:Project;style:string}) {
  const coords = (row:Position[]) => row.map(p => project(p).join(",")).join(" ");
  if (geometry.type === "Point") {
    const [x,y] = project(geometry.coordinates);
    return <circle cx={x} cy={y} r={style === "context" ? 1.5 : 4.5} className={style}/>;
  }
  return geometry.type === "LineString" ? <polyline points={coords(geometry.coordinates)} className={style} fill="none"/> :
    <path d={geometry.coordinates.map(r => "M"+coords(r)+"Z").join(" ")} fillRule="evenodd" className={style}/>;
}

// A small, north-up tangent plane, centred on the actual address. Keep the stored
// geometry in longitude/latitude and use the SVG transform for pointer precision.
export default function CheckPlan({record,field,shape,change,drawing,value,onSelect,editable}:{record:PropertyRecord;field:Reading;shape?:Geometry;
  value?:string;editable:boolean;onSelect:(field:Reading)=>void;
  change:(value?:Geometry)=>void;drawing:(active:boolean)=>void}) {
  const [tool,setTool] = useState<Draw>();
  const [points,setPoints] = useState<Position[]>([]);
  const [node,setNode] = useState<number>();
  const [problem,setProblem] = useState("");
  const {lon,lat} = record.address;
  const projection = localMercator({lon,lat});
  const local:Project = ([x,y])=>{
    const [east,north] = projection.project(x,y);
    return [east,-north];
  };
  const entries = useMemo(() => field.key === waterEntry ? modelEntries(record.readings) : [],[record,field.key]);
  const match = nearestEntry(entries,value,shape);
  const context = useMemo(() => {
    const seen = new Set<string>();
    return record.readings.flatMap(r => {
      if (!r.geometry || !["land","buildings","roofs","trees","objects","street","ground"].includes(r.dimension)) return [];
      const key = JSON.stringify(r.geometry);
      if (seen.has(key)) return [];
      seen.add(key);
      return [{dimension:r.dimension,field:r,shape:r.geometry}];
    });
  },[record]);
  const feature = [...(field.geometry ? vertices(field.geometry) : []),...(shape ? vertices(shape) : [])].map(local);
  const lot = context.find(r=>r.field.key === "metric.lot");
  const site = [...(lot ? vertices(lot.shape) : []),...entries.map(e => e.position),[lon,lat] as Position].map(local);
  const focus = feature.length ? fit(feature,16) : undefined;
  const viewport = useCheckViewport(fit([...site,...feature],38),focus);
  const {tx,ty,scale} = viewport;
  const project:Project = p => {const [x,y]=local(p);return [x*scale+tx,y*scale+ty];};
  const size = [0.5,1,2,5,10,20,50,100,200,500,1000].filter(m => m*scale<=70).pop() || 0.5;
  const [px,py] = project([lon,lat]);
  const marked = shape ? vertices(shape) : [];
  const end = () => {setPoints([]);setTool(undefined);setNode(undefined);setProblem("");drawing(false);};
  function draw(event:MouseEvent<SVGSVGElement>) {
    const p = svgPoint(event);
    if (!p || !editable) return;
    const [x,y] = projection.unproject((p.x-tx)/scale,(ty-p.y)/scale);
    const point:Position = [+x.toFixed(8),+y.toFixed(8)];
    if (tool === "point") { change({type:"Point",coordinates:point});end(); }
    else if (tool) {
      if (points.length && points.at(-1)?.join(",") === point.join(",")) return;
      setPoints([...points,point]);
    } else if (node != null && shape) { change(replaceVertex(shape,node,point));end(); }
  }
  function inspect(e:MouseEvent<SVGGElement>,reading:Reading) {
    if (tool || node != null) return;
    e.stopPropagation();
    if (reading.dimension !== field.dimension || JSON.stringify(reading.geometry)!==JSON.stringify(field.geometry)) onSelect(reading);
  }
  const shapeToSave = tool && makeGeometry(tool,points);
  const target = node ?? 0;
  return <div className="pr-plan">
    <div className="pr-map">
      <svg viewBox="0 0 360 184" role="img" aria-label="North-up property plan" tabIndex={0} {...viewport.events}
        onClick={draw} data-active={!!tool || node != null}>
        <desc>Drag or use the arrow keys to pan. Plus and minus zoom. Home fits the property.</desc>
        {context.map((r,i) => <g key={i} data-subject={r.field.key} onClick={e=>inspect(e,r.field)}>
          <title>{r.field.subject}</title><Shape geometry={r.shape} project={project}
            style={r.dimension==="land"?"lot":r.dimension==="trees"?"tree":r.dimension==="roofs"?"roof":"context"}/>
        </g>)}
        {entries.map(({position,field:r,id}) => {
          const [x,y] = project(position);
          return <circle key={id} cx={x} cy={y} r={id===match?.id ? 4 : 2.6} className="pr-entry"><title>{r.subject}</title></circle>;
        })}
        {match && shape?.type==="Point" && <polyline points={[project(match.position),project(shape.coordinates)].map(p=>p.join(",")).join(" ")}
          fill="none" stroke="#007499" strokeWidth="1.6" strokeDasharray="3 2"/>}
        {field.geometry && <Shape geometry={field.geometry} project={project} style="source"/>}
        <path d={`M${px-4} ${py}h8M${px} ${py-4}v8`} stroke="#385465" strokeWidth="1.4"/>
        {shape && <Shape geometry={shape} project={project} style="observed"/>}
        {!!points.length && <polyline fill="none" className="observed" points={points.map(p=>project(p).join(",")).join(" ")}/>}
        {editable && (tool ? points : marked).map((p,i) => {
          const [x,y] = project(p);
          return <circle key={i} cx={x} cy={y} r={node === i ? 5 : 3.5} fill={node === i ? "#9b3807" : "#d56923"} stroke="white" strokeWidth="1.25"
            onClick={e => { if (!tool) { e.stopPropagation();setNode(node === i ? undefined : i); } }}/>;
        })}
        <g transform="translate(17 24)" fill="#344e56"><text textAnchor="middle" y="-7">N</text><path d="M0,-4 L4,7 0,4 -4,7Z"/></g>
        <path d={`M13 163v5h${size*scale}v-5`} stroke="#47656d" fill="none"/><text x="13" y="159">{size} m</text>
      </svg>
      <div className="pr-zoom">
        <button type="button" aria-label="Zoom in" disabled={viewport.atMax} onClick={()=>viewport.zoom(1.5)}><Plus size={14}/></button>
        <button type="button" aria-label="Zoom out" disabled={viewport.atMin} onClick={()=>viewport.zoom(1/1.5)}><Minus size={14}/></button>
        {focus && <button type="button" title="Fit selected feature" aria-label="Fit selected feature" onClick={viewport.focus}><Focus size={14}/></button>}
        <button type="button" title="Fit property" aria-label="Fit property" onClick={viewport.fitSite}><Redo size={14}/></button>
      </div>
    </div>
    <div className="pr-map-key"><span>Property</span>{field.geometry && <span>Source</span>}{entries.length>0 && <span className="pr-water-key">Modelled entries</span>}{shape && <span data-mark="">Observed</span>}
      <small>WGS84</small></div>
    {field.key === waterEntry && <p className="pr-compare">{match ?
      <><b>{distanceLabel(match.metres)}</b> from the nearest modelled entry · {match.field.subject}. The terrain grid uses 2 m cells.</> :
      entries.length ? editable ? "Choose Yes and mark a point to compare it with the modelled entries." : "Blue points mark modelled entries on the 2 m grid." :
        "No modelled entry points available for comparison."}</p>}
    {editable && <><div className="pr-controls">
      {shapeButtons.map(([mode,label,Icon])=><button type="button" key={mode} aria-pressed={tool===mode} disabled={!!tool && !!points.length}
        onClick={() => { if (tool === mode) end(); else { setTool(mode);setNode(undefined);drawing(true); } }}><Icon size={14}/>{label}</button>)}
      {shape && !tool && <button type="button" onClick={()=>{change();end();}} aria-label="Remove observed geometry"><Trash2 size={14}/></button>}
    </div>
    {tool && <div className="pr-draw-actions">
      <small>{tool === "point" ? "Tap once to set the observed point." : `Tap to add corners · ${points.length} placed`}</small>
      {tool!=="point" && <><button type="button" aria-label="Undo last point" disabled={!points.length} onClick={()=>setPoints(points.slice(0,-1))}><Undo2 size={14}/></button>
        <button type="button" disabled={!shapeToSave} onClick={()=>{if (shapeToSave) {change(shapeToSave);end();}}}><Check size={14}/>Finish</button></>}
      <button type="button" aria-label="Cancel drawing" onClick={end}><X size={14}/></button>
    </div>}
    {node != null && <p className="pr-help"><MousePointer2 size={13}/> Select a new position for point {node+1}, or select it again to cancel.</p>}
    {!tool && <details className="pr-coordinates" open={node != null}>
      <summary>{shape ? `${shape.type} · ${marked.length} ${marked.length === 1 ? "point" : "points"} · Edit coordinates` : "Enter exact coordinates"}</summary>
      {marked.length>1 && <select aria-label="Vertex" value={target} onChange={e=>setNode(Number(e.target.value))}>
        {marked.map((_,i)=><option value={i} key={i}>Point {i+1}</option>)}</select>}
      <form key={String(marked[target])} onSubmit={e => {
        e.preventDefault();
        const values = new FormData(e.currentTarget);
        const point:Position = [Number(values.get("longitude")),Number(values.get("latitude"))];
        if (!point.every(Number.isFinite) || Math.abs(point[0])>180 || Math.abs(point[1])>90) {setProblem("Invalid WGS84 position.");return;}
        change(shape ? replaceVertex(shape,target,point) : {type:"Point",coordinates:point});end();
      }}>
        <label>Longitude<input required type="number" step="any" min="-180" max="180" name="longitude" defaultValue={marked[target]?.[0]}/></label>
        <label>Latitude<input required type="number" step="any" min="-90" max="90" name="latitude" defaultValue={marked[target]?.[1]}/></label>
        <button className="fw-button" type="submit">Set</button>
      </form>
      {shape && marked.length>(shape.type==="LineString" ? 2 : 3) &&
        <button type="button" className="fw-text-button" onClick={()=>{change(removeVertex(shape,target));end();}}>Remove point {target+1}</button>}
      {problem && <p className="pr-error" role="alert">{problem}</p>}
    </details>}</>}
  </div>;
}
