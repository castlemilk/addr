import { useEffect, useMemo, useRef, useState, type ReactNode, type PointerEvent as ReactPointerEvent } from "react";
import { ArrowDown, ChevronDown, Eye, EyeOff, Focus, Layers3, Minus, Plus } from "lucide-react";
import { bounds, colour, contextPhotos, coversPlan, focusPoints, mainOutlines, rankedPhotos, streetBounds, surveyFrame } from "@/lib/explorer/plan";
import { format } from "@/lib/explorer/display";
import { localPoint } from "@/lib/explorer/geometry";
import type { Item, Layer, PropertyData, Shape } from "@/lib/explorer/types";
import type { RoofPlan } from "@/lib/sites/client";
import { AerialSun } from "../sites/RoofPreview";
import StreetBackdrop from "../sites/StreetBackdrop";
import SurveyLocator from "./SurveyLocator";
import type { Mark as SurveyMark } from "@/lib/survey-marks";
import type { ScenePoint } from "@/lib/scene-types";

function draw(rings: Shape, close = true) {
  return rings.map(ring => "M"+ring.map(pair => pair.join(",")).join("L")+(close ? "Z" : "")).join("");
}

const priority = (item: Item) => item.shape==="point" ? 6 : item.shape==="line" ? 5 : item.kind==="lot" ? 0 :
  item.kind==="strip" ? 1 : item.group==="ground" || item.kind==="building" ? 2 : item.group==="objects" ? 4 : 3;

const layerLabels = {
  lot:"Lot boundary",primary:"Selected roof",building:"Mapped buildings",aerial:"Aerial roof",structure:"Other roofs",
  strip:"Nature strip",path:"Possible paths",crossing:"Possible crossings",trail:"Mapped trails",
  elevation:"Elevation",survey:"Survey points",trees:"Tree crowns",ground:"Ground cover",objects:"Objects",
};
type LayerKey = keyof typeof layerLabels;
function category(item: Item): LayerKey {
  if (item.group==="roofs" || item.group==="street") {
    return Object.hasOwn(layerLabels,item.kind) ? item.kind as LayerKey : "strip";
  }
  return item.group;
}

function paint(item: Item, active: boolean, photo: boolean) {
  if (active) return photo ? "#ffce67" : "#b74a17";
  if (!photo) return colour(item);
  if (item.kind==="lot") return "#fffcf4";
  if (item.kind==="strip" || item.kind==="frontage") return "#45f4ce";
  if (item.kind==="contour") return "#8bffe3";
  if (item.kind==="profile") return "#ffcc60";
  if (item.kind==="tree") return "#8cee84";
  if (item.kind==="trail") return "#e7c7fa";
  if (item.kind==="crossing") return "#fca783";
  if (item.kind==="path" || item.kind==="footpath") return "#c6b3ff";
  if (item.kind==="aerial" || item.kind==="building") return "#ffc0cd";
  if (item.group==="survey") return item.kind==="lotPoint" ? "#93eaff" : "#ffe497";
  return "#83e7ff";
}

/** Place one reading per level, away from the ends of the section and nearby labels. */
function contourLabels(shapes:Item[], project:(p:ScenePoint)=>number[], ends:ScenePoint[] | undefined,
  size:{w:number;h:number}, photo:boolean) {
  const occupied=ends?.map(project) ?? [];
  const labels=new Set<string>();
  return shapes.filter(item=>item.kind==="contour").map(item=>{
    if (labels.has(item.label)) return null;
    const path=item.rings[0];
    const a=project(path[0]), b=project(path[path.length-1]);
    if (Math.hypot(b[0]-a[0],b[1]-a[1])<78) return null;
    for (const [x,y] of [a,b].sort((p,q)=>p[0]-q[0])) {
      const cx=x+(x<(a[0]+b[0])/2 ? 25 : -25), cy=y-10;
      if (cx<25 || cx>size.w-25 || cy<62 || cy>size.h-57 ||
          occupied.some(([u,v])=>Math.abs(cx-u)<48 && Math.abs(cy-v)<27)) continue;
      labels.add(item.label);
      occupied.push([cx,cy]);
      return <text key={item.key} x={cx} y={cy+4} textAnchor="middle" fontSize={13} fontWeight={650}
        fill={photo ? "#ccfff4" : "#08594e"} stroke={photo ? "#183836" : "#fbfdfb"} strokeWidth={3}
        paintOrder="stroke" pointerEvents="none">{item.label.split(" ")[0]} m</text>;
    }
    return null;
  });
}

function Mark({ item, active, photo, scale, select }: {
  item:Item; active:boolean; photo:boolean; scale:number; select:()=>void;
}) {
  const tint = paint(item,active,photo);
  const lines = item.shape==="line";
  const [x,y] = item.rings[0][0];
  const lot = item.kind==="lot";
  const point = item.shape==="point";
  const path = point ? "" : draw(item.rings,!lines);
  const dashed = item.kind==="trail" || item.kind==="aerial" || (item.kind==="contour" && !active);
  return <g className="ex-mark" data-key={item.key} data-kind={item.kind} data-selected={active} onClick={event => {
    event.stopPropagation(); select();
  }}>
    <title>{item.label}</title>
    {point ? <>
      {active && item.radius && <circle cx={x} cy={y} r={item.radius} fill={tint} fillOpacity=".15"
        stroke={tint} vectorEffect="non-scaling-stroke" strokeWidth="1.5" strokeDasharray="4 4" pointerEvents="none"/>}
      <circle cx={x} cy={y} r={11/scale} fill="transparent"/>
      <circle cx={x} cy={y} r={(active?7:4.7)/scale} fill={tint} stroke={photo ? "#173432" : "white"} strokeWidth={1.8/scale}/>
    </> : <>
      {photo && <path d={path} stroke="#0e2626" strokeOpacity=".62" strokeWidth={active ? 5 : 3.5}
        vectorEffect="non-scaling-stroke" fill="none" pointerEvents="none" strokeDasharray={dashed ? "5 4" : undefined}/>}
      <path className="ex-shape" d={path} fill={lines ? "none" : tint} fillRule="evenodd"
        fillOpacity={lot ? active ? .09 : .025 : active ? photo ? .22 : .29 : photo ? .14 : .21}
        stroke={tint} strokeWidth={active ? 3 : lot ? 2 : 1.7} strokeDasharray={dashed ? "5 4" : undefined}
        vectorEffect="non-scaling-stroke" strokeLinejoin="round" pointerEvents={lot ? "stroke" : "visiblePainted"}/>
      {!!item.segments?.length && <path d={draw(item.segments,false)} fill="none" stroke={tint}
        strokeOpacity=".86" vectorEffect="non-scaling-stroke" strokeWidth="1.25" pointerEvents="none"/>}
    </>}
  </g>;
}

/** Aggregate colour classes in roughly metre-sized cells without displaying the licensed source tiles. */
function SurfaceGrid({ data }: { data:PropertyData }) {
  const cells = useMemo(()=>data.street.map(({front,strip},i)=>{
    if (!strip?.grid) return null;
    const { columns,rows,green,dark }=strip.grid;
    const [a,b,c]=[front[0],front[1],strip.roadEdge[0]].map(([lon,lat])=>localPoint(data.address,lon,lat));
    const matrix=[(b[0]-a[0])/columns,(b[1]-a[1])/columns,(c[0]-a[0])/rows,(c[1]-a[1])/rows,...a];
    const levels = new Map<number,string[]>();
    for (let k=0;k<columns*rows;k++) {
      const level = Number(green[k])>=Number(dark[k]) ? Number(green[k]) : -Number(dark[k]);
      if (!level) continue;
      const blocks = levels.get(level) ?? [];
      blocks.push("M"+k%columns+" "+Math.floor(k/columns)+"h1v1h-1Z");
      levels.set(level,blocks);
    }
    return <g key={i} transform={"matrix("+matrix.join(" ")+")"} pointerEvents="none">
      {[...levels].map(([key,bands])=><path key={key} d={bands.join("")}
        fill={key>0 ? "#34e08c" : "#5046bf"} fillOpacity={Math.abs(key)*.09}/>)}
    </g>;
  }),[data]);
  return <>{cells}</>;
}

const identity = { x:0, y:0, zoom:1, site:false, ufi:undefined as number|undefined };
export default function Plan({ data,layer,selected,onSelect,hover,cover,profilePoint,overlay,roof,mark,selectionBelow }: {
  mark?:SurveyMark; roof?:RoofPlan; selectionBelow?:boolean;
  profilePoint:number; overlay?:{drawing:(scale:number)=>ReactNode;description:string;visible:boolean;onToggle:()=>void};
  data:PropertyData; layer:Layer; selected?:Item; hover?:string; onSelect:(key:string)=>void; cover:boolean;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [size,setSize] = useState({ w:680, h:500 });
  const [view,setView] = useState({...identity,ufi:mark?.ufi});
  // Reframe on both open and close, preserving layers and the chosen photo.
  if (view.ufi!==mark?.ufi) setView({...identity,ufi:mark?.ufi});
  const locating=mark && !view.site;
  const point = useMemo(()=>mark && localPoint(data.address,mark.lon,mark.lat),[data.address,mark]);
  const [background,setMode] = useState<"Aerial"|"Plan">();
  const [scene,setScene] = useState("");
  const [failed,setFailed] = useState<string[]>([]);
  const [loaded,setLoaded] = useState("");
  const [overrides,setOverrides] = useState<Partial<Record<LayerKey,boolean>>>({});
  const [outlinesVisible,setShow] = useState(true);
  const show=overlay?.visible ?? outlinesVisible;
  const drag = useRef<{ x:number; y:number; start:typeof identity; moved:boolean } | null>(null);
  const settings = useRef<HTMLDetailsElement>(null);
  const points = useMemo<ScenePoint[]>(()=>locating && point ? [[0,0],point] : focusPoints(data.items,layer),
    [data.items,layer,locating,point]);
  const box = bounds(points);
  const choices = useMemo(() => rankedPhotos(data.photos,points,layer==="trees" ? data.canopy?.scene : undefined),
    [data.photos,points,data.canopy,layer]);
  const photo = choices.find(p=>p.scene===scene) ?? choices[0];
  const partial=mark && photo && !coversPlan(photo,points);
  const mode=background ?? (partial || layer==="trees" || layer==="survey" ? "Plan" : "Aerial");
  const image = mode==="Aerial" && photo && !failed.includes(photo.sha) ? photo : null;
  const aerial = !!image && image.sha===loaded;
  const defaults = useMemo(() => new Set(mainOutlines(data.items,layer)),[data.items,layer]);
  const categories = (Object.keys(layerLabels) as LayerKey[]).filter(c=>data.items.some(i=>category(i)===c));
  const profileKey = selected?.kind==="profile" ? selected.key : "profile-0";
  const visible = (i:Item) => (overrides[category(i)] ?? defaults.has(i)) &&
    (i.kind!=="profile" || i.key===profileKey);
  const highlighted = locating ? undefined : hover ?? selected?.key;
  const disabledHighlight = selected && overrides[category(selected)]===false;
  const shapes = data.items.filter(i=>(!locating || i.kind!=="profile") &&
    (visible(i) || (i.key===highlighted && overrides[category(i)]!==false)))
    .sort((a,b)=>priority(a)-priority(b) || Number(a.key===highlighted)-Number(b.key===highlighted) || (b.area??0)-(a.area??0));
  // The report shows the selection below the map. Fit between the layer
  // switch and scale, leaving the right-hand zoom controls clear of the lot.
  const top = size.w<520 ? 58 : 66;
  const bottom = size.w<520 ? 50 : 60;
  const margin = selectionBelow ? top+bottom : size.w<520 ? overlay ? 102 : 158 : 132;
  const shift = selectionBelow ? (top-bottom)/2 : !locating && size.w<520 ? overlay ? 5 : -12 : 0;
  const frame = locating && point ? surveyFrame(size,point) : undefined;
  const fit = frame?.scale ?? Math.min((size.w-(selectionBelow ? 84 : 56))/Math.max(12,box.width),Math.max(64,size.h-margin)/Math.max(12,box.height));
  const scale = fit*view.zoom;
  const ox = size.w/2 + (frame?.shift ?? (selectionBelow ? -18 : 0)) - (box.x+view.x)*scale;
  const oy = size.h/2 + shift + (box.y+view.y)*scale;
  const context = useMemo(()=> image && !scene ? contextPhotos(data.photos,image,size.w,size.h,ox,oy,scale) : [],
    [image,scene,data.photos,size.w,size.h,ox,oy,scale]);
  const scaleMetres = [1000,500,200,100,50,25,20,10,5,2,1,.5].find(m=>m*scale<=92) ?? .25;
  const tile = scaleMetres * scale;
  const transform = "translate("+ox+","+oy+") scale("+scale+","+(-scale)+")";
  const pointed = shapes.find(i=>i.key===highlighted);
  const lit=roof?.visible && roof.sunlight && !overlay && pointed?.kind==="primary"
    ? roof.sunlight.planes[roof.active] : undefined;
  const transect = shapes.find(i=>i.key===profileKey)?.rings[0];
  const reset = () => setView({...identity,ufi:mark?.ufi,site:!!mark});
  const zoom = (factor:number) => setView({...view,zoom:Math.min(12,Math.max(.55,view.zoom*factor))});
  const stopDrag = (e:ReactPointerEvent<SVGSVGElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (drag.current && !drag.current.moved) drag.current=null;
  };
  useEffect(() => {
    const target = host.current;
    if (!target) return;
    const resize = new ResizeObserver(([entry]) => {
      const { width,height } = entry.contentRect;
      if (width>100 && height>150) setSize({w:width,h:height});
    });
    resize.observe(target);
    const dismiss = (event:PointerEvent) => {
      if (settings.current && !settings.current.contains(event.target as Node)) settings.current.open=false;
    };
    document.addEventListener("pointerdown",dismiss);
    return () => {resize.disconnect();document.removeEventListener("pointerdown",dismiss);};
  },[]);
  const numberLabels = layer==="trees" && shapes.filter(i=>i.kind==="tree").length<=32;
  const project = ([x,y]:ScenePoint):ScenePoint => [ox+x*scale,oy-y*scale];
  const streets=mark && data.surveyMarks && (!image || partial)
    ? streetBounds(data.address,data.surveyMarks.radiusM,view.site ? box : undefined) : undefined;
  const planLabel = locating ? `${mark.name}, ${mark.distanceM.toFixed(1)} m from the address pin. North up.`
    : "North-up site plan. Select a feature here or in the list.";
  const reframe=mark && (view.site || view.zoom!==1 || !!view.x || !!view.y);
  return <div className="ex-plan" ref={host} tabIndex={mark ? -1 : undefined} data-photo={aerial} data-scene={aerial ? image?.scene : undefined}>
    {streets && <StreetBackdrop photo origin={data.address} bbox={streets} size={{width:size.w,height:size.h}}
      view={{x:(size.w/2-ox)/scale,y:(size.h/2-oy)/scale,scale}} retryClass="ex-street-retry"/>}
    <svg viewBox={"0 0 "+size.w+" "+size.h} role="img" aria-label={overlay?.description ?? planLabel}
      style={{touchAction:view.zoom>1 ? "none" : "pan-y"}}
      onPointerDown={event=>{
        if (event.button!==0) return;
        drag.current = {x:event.clientX,y:event.clientY,start:view,moved:false};
      }}
      onPointerMove={event=>{
        const start=drag.current;
        if (!start || event.buttons!==1) return;
        const dx=event.clientX-start.x, dy=event.clientY-start.y;
        if (!start.moved && Math.hypot(dx,dy)<6) return;
        start.moved=true;
        event.currentTarget.setPointerCapture(event.pointerId);
        setView({ ...start.start, x:start.start.x-dx/scale, y:start.start.y+dy/scale });
      }}
      onPointerUp={stopDrag} onPointerCancel={()=>{drag.current=null;}}
      onClickCapture={event=>{ if (drag.current?.moved) { event.stopPropagation();drag.current=null; } }}>
      <defs>
        <pattern id="site-grid" width={tile} height={tile} x={ox} y={oy} patternUnits="userSpaceOnUse">
          <path d={"M0 "+tile+"V0H"+tile} fill="none" stroke="#c6dbd5" strokeWidth="1.2"/>
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill="url(#site-grid)" opacity={streets ? .25 : 1}/>
      <g transform={transform}>
        {context.map(p=><image key={p.sha} href={"/api/scenes/image?"+new URLSearchParams({id:p.scene,version:p.sha})}
          width={p.width} height={p.height} preserveAspectRatio="none" transform={"matrix("+p.pixelToMeters.flat().join(" ")+")"}/>)}
        {image && <image key={image.sha} href={"/api/scenes/image?"+new URLSearchParams({id:image.scene,version:image.sha})}
          width={image.width} height={image.height} preserveAspectRatio="none"
          transform={"matrix("+image.pixelToMeters.flat().join(" ")+")"}
          onLoad={()=>setLoaded(image.sha)} onError={()=>setFailed(prev=>[...prev,image.sha])}/>}
        {aerial && <rect x={(-ox)/scale} y={(oy-size.h)/scale} width={size.w/scale} height={size.h/scale} fill="#092722" opacity={show ? .13 : 0}/>}
        {show && (overlay ? overlay.drawing(scale) : shapes.map((i,index)=><g key={i.key}>
          <Mark item={i} active={i.key===highlighted} photo={aerial} scale={scale} select={()=>onSelect(i.key)}/>
          {i.kind==="primary" && roof?.sunlight && <g onClick={()=>{ if (selected?.key!==i.key) onSelect(i.key); }}>
            <AerialSun roof={roof} lon={data.address.lon} lat={data.address.lat}/>
          </g>}
          {cover && i.kind==="strip" && shapes[index+1]?.kind!=="strip" && <g data-surface=""><SurfaceGrid data={data}/></g>}
        </g>))}
      </g>
      {mark && point && <SurveyLocator mark={mark} pin={project([0,0])} point={project(point)} compact={view.site}/>}
      {show && !locating && !overlay && layer==="elevation" && <>
        {contourLabels(shapes,project,transect,size,aerial)}
        {transect && <g pointerEvents="none">
          {transect.map(([x,y],i)=><g key={i} transform={"translate("+(ox+x*scale)+","+(oy-y*scale)+")"}>
            <circle r="12" fill="#ac451a" stroke="white" strokeWidth="2"/>
            <text textAnchor="middle" dy="4" fill="white" fontWeight="bold" fontSize="12">{i?"B":"A"}</text>
          </g>)}
          <circle data-profile-point="" cx={ox+(transect[0][0]+profilePoint*(transect[1][0]-transect[0][0]))*scale}
            cy={oy-(transect[0][1]+profilePoint*(transect[1][1]-transect[0][1]))*scale}
            r={6} stroke="white" strokeWidth={2} fill="#076a5d"/>
        </g>}
      </>}
      {show && numberLabels && shapes.filter(i=>i.kind==="tree").map(item=>{
        const { x,y }=bounds(item.rings[0]);
        const [u,v]=project([x,y]);
        return <g key={item.key} transform={"translate("+u+","+v+")"} pointerEvents="none">
          <circle r="10.5" fill={highlighted===item.key ? "#b74816" : "#0b5a50"} stroke="white" strokeWidth="1.25"/>
          <text y=".34em" fontSize="11" fontWeight="650" textAnchor="middle" fill="white">{item.label.split(" ").at(-1)}</text>
        </g>;
      })}
      <g className="ex-north" transform={"translate("+(size.w-31)+",84)"} pointerEvents="none">
        <text textAnchor="middle" fontSize="12" fontWeight="660">N</text><path d="M0 4L-6 18L0 14L6 18Z"/><path d="M0 10V29" strokeWidth="1.8"/>
      </g>
    </svg>
    <div className="ex-tools">
      <div className="ex-switch" role="group" aria-label="Plan background">
        {(["Plan","Aerial"] as const).map(opt=><button type="button" key={opt} disabled={opt==="Aerial" && !photo}
          aria-pressed={opt==="Aerial" ? !!image : !image} onClick={()=>setMode(opt)}>{opt}</button>)}
      </div>
      {overlay ? <button type="button" className="ex-btn" aria-pressed={show} onClick={overlay.onToggle}>
        {show ? <Eye size={16}/> : <EyeOff size={16}/>}Overlay
      </button> : <details ref={settings} className="ex-layers" onKeyDown={e=>{if(e.key==="Escape") { e.currentTarget.open=false; e.currentTarget.querySelector("summary")?.focus(); }}}>
        <summary><Layers3 size={16}/>Layers<ChevronDown size={14}/></summary>
        <div>
          <label><input type="checkbox" checked={show} onChange={e=>setShow(e.target.checked)}/>Show outlines</label>
          {roof?.sunlight && <label><input type="checkbox" disabled={!show} checked={roof.visible} onChange={e=>roof.show(e.target.checked)}/>Roof sunlight</label>}
          {categories.map(c=><label key={c}><input data-layer={c} type="checkbox" checked={overrides[c] ?? shapes.some(i=>category(i)===c)}
            disabled={!show} onChange={e=>setOverrides({...overrides,[c]:e.target.checked})}/>{layerLabels[c]}</label>)}
          {choices.length>0 && <label>Photo <select value={scene} onChange={e=>{setScene(e.target.value);setMode("Aerial");}}>
            <option value="">Auto · with context</option>
            {choices.map((p,i)=><option key={p.scene} value={p.scene}>{i+1} · {p.scene}</option>)}
          </select></label>}
          <button type="button" onClick={()=>{setShow(true);setOverrides({});setScene("");roof?.show(true);reset();}}>Reset layers</button>
        </div>
      </details>}
    </div>
    <div className="ex-zoom">
      <button type="button" aria-label="Zoom in" onClick={()=>zoom(1.35)}><Plus size={18}/></button>
      <button type="button" aria-label="Zoom out" onClick={()=>zoom(1/1.35)}><Minus size={18}/></button>
      <button type="button" aria-label="Fit site" title="Fit site" onClick={reset}><Focus size={17}/></button>
    </div>
    <div className="ex-scale">{format(scaleMetres,"m")}<i style={{width:tile}}/></div>
    {show && lit && <button type="button" className="ex-tag" title="Inspect direct sun on this facet"
      onClick={()=>host.current?.closest("main")?.querySelector("[data-roof-light]")?.scrollIntoView({block:"center"})}>
      <i style={{background:lit.colour}}/><span>Facet {lit.index+1} · {format(lit.hours,"h")} sun</span>
      <ArrowDown size={14} aria-hidden/>
    </button>}
    {reframe && <button type="button" className="ex-tag" aria-label="Fit pin and mark"
      onClick={()=>setView({...identity,ufi:mark.ufi})}><Focus size={15}/>Fit pin and mark</button>}
    {!selectionBelow && !mark && show && pointed && !lit && <button type="button" className="ex-tag" title="Show feature details"
      onClick={()=>host.current?.closest(".ex-board")?.querySelector(".ex-insights")?.scrollIntoView({block:"nearest"})}>
      <i style={{background:paint(pointed,true,aerial)}}/><span>{pointed.label}</span>
      {pointed.kind==="strip" ? " · "+format(pointed.width,"m") : pointed.height ? " · "+format(pointed.height,"m") : pointed.area ? " · "+format(pointed.area,"m²",0) : ""}
      <ArrowDown size={14} aria-hidden/>
    </button>}
    {!mark && show && !hover && disabledHighlight && <button type="button" className="ex-tag" onClick={()=>{
      setOverrides({...overrides,[category(selected)]:true});
    }}>Show {layerLabels[category(selected)].toLowerCase()}</button>}
    {streets && !aerial && <div className="ex-credit">Vicmap © State of Victoria</div>}
    {aerial && <div className="ex-credit">{partial ? "Partial aerial · " : context.length>0 && "Joined photos · "}© {image.provider==="esri" ? "Esri" : image.provider==="google" ? "Google" : image.provider==="apple" ? "Apple" : "Source imagery"}{streets && " · Vicmap"}</div>}
    {image && !aerial && <span className="ex-notice" role="status">Loading photo…</span>}
    {photo && failed.includes(photo.sha) && mode==="Aerial" && <span className="ex-notice" role="status">Photo unavailable · showing plan</span>}
  </div>;
}
