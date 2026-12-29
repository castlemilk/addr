import { useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { Images, Scan, Crosshair, Focus, Minus, MousePointer2, Plus, SquareDashed, Pentagon, X, Check, Undo2 } from "lucide-react";
import { clipPaths, contains, district, fit, fitSites, hitMatchPin, maxScale, paintDistrict, screen, showMatchPins, streetPins, world, type Theme, type View, type XY } from "@/lib/sites/map";
import { blockScales, blockSummary, excess, type BlockMetric } from "@/lib/sites/heat";
import { addressParts, changeQuery, format } from "@/lib/explorer/display";
import { localMercator } from "@/lib/local-mercator";
import { gridIndex } from "@/lib/scenarios/cartography";
import { regionRing } from "@/lib/sites/region";
import { useSites, type RoofPlan, type SiteLayers } from "@/lib/sites/client";
import { roofLonLat, roofPaths } from "@/lib/sites/roof";
import { FacetPaths, facetLabel } from "./RoofPreview";
import { crossingSummary, sewerLocations, type HeatReading, type SiteQuery, type SiteResults } from "@/lib/sites/types";
import { drainageSummary } from "./DrainageFilters";
import PhotoPoints from "./PhotoPoints";
import { SelectedDetail } from "./SiteSketch";
import styles from "./sites.module.css";

// The drawing tools stand at the middle of the foot of the map. A label this near them would lie over them.
const DRAW={across:190,above:86};

type Tool="pan"|"box"|"polygon";
type Props={
  data:SiteResults; roof:RoofPlan; detail:SiteLayers; selection?:SiteResults; filtering:boolean; selected?:number; pick:(id:number)=>void;
  heatMetric:BlockMetric; filterBlock:(code:string)=>void;
  focus:boolean; theme:Theme; clipped:boolean; toggleClips:(on:boolean)=>void;
  query:SiteQuery; changeArea:(bbox:string|null,polygon:string|null)=>void;
};
const distance=(a:XY,b:XY)=>Math.hypot(b[0]-a[0],b[1]-a[1]);
const centre=(a:XY,b:XY):XY=>[(a[0]+b[0])/2,(a[1]+b[1])/2];
const bounds=(a:XY,b:XY):XY[]=>[a,[b[0],a[1]],b,[a[0],b[1]]];
const fixed=(v:number)=>Number(v.toFixed(9));

export default function SiteMap({data,roof,detail,selection,filtering,selected,pick,focus,theme,heatMetric,filterBlock,clipped,toggleClips,query,changeArea}:Props) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const facets=useRef<SVGGElement>(null);
  const baseMap=useMemo(()=>district(data),[data]);
  const map=useMemo(()=>streetPins(baseMap,selection?.streetMatches),[baseMap,selection?.streetMatches]);
  const matches=useMemo(()=>filtering ? new Set(selection?.matchedIds) : undefined,[filtering,selection]);
  const themePercent=theme==="photos" ? selection?.photoPercent : theme==="control" ? selection?.controlPercent : undefined;
  const utilityMatches=theme==="utilities" ? selection?.utilityMatches : undefined;
  const lineSource=theme==="utilities" ? selection?.utilityIndex?.options.find(o=>o.layer===query.utilityLayer) : undefined;
  const sewerMatches=theme==="sewer" ? selection?.sewerMatches : undefined;
  const drainageMatches=theme==="hydro" ? selection?.hydroMatches : theme==="drainage" ? selection?.drainageMatches : undefined;
  const heat=theme==="heat";
  const [peek,setPeek]=useState<{value?:HeatReading;view:View}>();
  const fitMatches=heat || theme==="hydro" || theme==="drainage" || theme==="photos" || theme==="sewer" || theme==="utilities";
  const fittedSites=fitMatches && filtering ? selection?.matchedIds : undefined;
  const [showPoints,setShowPoints]=useState(true);
  const reviews=theme==="photos" && query.photoReview && selection?.photoReviews;
  const [tool,setTool]=useState<Tool>("pan");
  const [size,setSize]=useState({width:0,height:0});
  const [hover,setHover]=useState<{text:string;at:XY;sample?:number}>();
  const [polygon,setPolygon]=useState<XY[]>([]);
  const [box,setBox]=useState<XY[]>([]);
  const [issue,setIssue]=useState("");
  const [moved,move]=useState<{id?:number;view:View;fittedSites?:number[]}>();
  const selectedSite=selected ? map.byId.get(selected) : undefined;
  const linked=detail.site?.addresses[0].id===selected ? detail.record : undefined;
  const selectedPin=useMemo(()=>linked ? map.project([linked.lon,linked.lat]) : selectedSite?.pin,[linked,map,selectedSite]);
  const pinBlock=detail.site?.heat?.block;
  const target=focus ? selectedSite?.row.id : undefined;
  const base=useMemo(()=>fit(map.bounds,size,26),[map,size]);
  const coverage=useMemo(()=>fittedSites && fitSites(map,fittedSites,size,reviews ? 86 : 42),[map,fittedSites,reviews,size]);
  const fitLabel=heat ? "Fit heat results" : theme==="hydro" ? "Fit Vicmap Hydro results" : theme==="drainage" ? "Fit drainage results" : theme==="photos" ? "Fit photo sites" : theme==="sewer" ? "Fit sewer results" : "Fit service crossings";
  const close=useMemo(()=>{
    if (!selectedSite) return base;
    if (heat && selectedPin) {
      const [x,y]=selectedPin;
      const radius=Math.max(185,Math.min(340,size.width*.32));
      const {left,right,top,bottom}=selectedSite.box;
      // Allow room for a long lot even if the street pin is at one end.
      const footprint=fit({left:Math.min(x,left),right:Math.max(x,right),top:Math.min(y,top),bottom:Math.max(y,bottom)},size,54);
      const scale=Math.max(base.scale,Math.min(size.width,size.height*1.34)/(2*radius));
      return footprint.scale<=scale || Math.max(y-top,bottom-y)*scale>size.height/2-50 ||
          Math.max(x-left,right-x)*scale>size.width/2-50
        ? {...footprint,scale:Math.min(scale,footprint.scale)} : {x,y,scale};
    }
    const focus=fit(selectedSite.box,size,45);
    const groupScale=theme==="hydro" || theme==="drainage" || theme==="utilities" || theme==="sewer" ? coverage?.scale??0 : 0;
    return {...focus,scale:Math.max(base.scale,focus.scale*.46,Math.min(focus.scale,groupScale))};
  },[selectedSite,size,base,theme,coverage,heat,selectedPin]);
  const view=moved && target===moved.id && moved.fittedSites===fittedSites ? moved.view : target ? close : coverage??base;
  const inspecting=heat && peek?.view===view ? peek : undefined;
  const heatCode=inspecting ? inspecting.value?.code : pinBlock?.code??query.heatBlock;
  const setView=(v:View)=>move({id:target,view:v,fittedSites});
  const canClip=["flood","planning","study","footprint","strip","control"].includes(theme);
  const overlay=useSites(canClip && clipped && theme!=="control" ? {overview:"clips",limit:1,snapshot:data.release.version} : undefined);
  const clips=theme==="control" && clipped ? selection?.clips : overlay.data?.clips;
  const layers=useMemo(()=>clips && clipPaths(clips,map.project),[clips,map]);
  const {hidden}=detail;
  const detailVisible=theme!=="control" && !fitMatches && !!detail.site && view.scale>.55 && detail.tab!=="roof";
  const lit=!!roof.sunlight;
  const model=roof.visible && roof.data?.catchment && (!roof.study.sun || lit) ? roof.data : undefined;
  const mark=!model && !(reviews && showPoints) && !(detailVisible && (detail.tab!=="flood" || detail.overlays?.length));
  const paths=useMemo(()=>{
    if (!model) return [];
    const lonLat=roofLonLat(model.origin);
    return roofPaths(model,p=>screen(view,size,map.project(lonLat(p))),lit);
  },[model,view,size,map,lit]);
  const area=useMemo(()=>{
    if (tool==="box" && box.length) return box;
    if (tool==="polygon") return polygon;
    try { return regionRing(query)?.map(map.project)??[]; } catch { return []; }
  },[box,polygon,tool,query,map]);

  useEffect(()=>{
    const el=canvas.current!;
    const observer=new ResizeObserver(([entry])=>{
      const {width,height}=entry.contentRect;
      setSize({width,height});
    });
    observer.observe(el);
    return ()=>observer.disconnect();
  },[]);
  useEffect(()=>{
    // Thousands of small vector paths and nested clips stall some GPU drivers.
    // Rasterise the district once per view. Drafts and roof picks live in SVG.
    const el=canvas.current,ctx=el?.getContext("2d",{alpha:false,willReadFrequently:true});
    if (!el || !ctx || !size.width || !size.height) return;
    const frame=requestAnimationFrame(()=>{
      const ratio=Math.min(2,window.devicePixelRatio);
      const w=Math.round(size.width*ratio),h=Math.round(size.height*ratio);
      if (el.width!==w || el.height!==h) { el.width=w;el.height=h; }
      paintDistrict(ctx,map,{theme,size,view,selected,selectedPin,matches,themePercent,sewerMatches,utilityMatches,drainageMatches,heatMetric,heatCode,layers,mark,hidden});
    });
    return ()=>cancelAnimationFrame(frame);
  },[layers,map,matches,themePercent,sewerMatches,utilityMatches,drainageMatches,heatMetric,heatCode,selected,selectedPin,size,theme,view,mark,hidden]);

  const zoom=(factor:number,point:XY=[size.width/2,size.height/2],current=view)=>{
    const [x,y]=world(current,size,point);
    const scale=Math.min(maxScale,Math.max(base.scale*.78,current.scale*factor));
    return {scale,x:x+(current.x-x)*current.scale/scale,y:y+(current.y-y)*current.scale/scale};
  };
  const local=(e:{clientX:number;clientY:number}):XY=>{
    const r=canvas.current!.getBoundingClientRect();
    return [e.clientX-r.left,e.clientY-r.top];
  };
  useEffect(()=>{
    const el=canvas.current!;
    const wheel=(e:WheelEvent)=>{
      if (tool!=="pan" || (e.target instanceof Element && e.target.closest("details[open]"))) return;
      e.preventDefault();
      const factor=Math.exp(-Math.min(250,Math.max(-250,e.deltaY*(e.deltaMode===1 ? 15 : 1)))*.0028);
      setView(zoom(factor,local(e)));
      setHover(undefined);
    };
    const surface=el.parentElement!;
    surface.addEventListener("wheel",wheel,{passive:false});
    return ()=>surface.removeEventListener("wheel",wheel);
  });

  function levelAt(position:XY) {
    const grid=detail.terrain.data?.grid;
    if (!grid || !detailVisible || !detail.show("grid")) return;
    const [lon,lat]=map.invert(world(view,size,position));
    const [east,north]=localMercator(grid.origin).project(lon,lat);
    const i=gridIndex(grid,east,north);
    const level=i!=null ? grid.values[i] : null;
    if (level!=null) return {text:level.toFixed(2)+" m AHD",at:position,sample:selected};
  }
  const facetAt=([x,y]:XY)=>facets.current ?
    Array.from(facets.current.querySelectorAll("path")).findIndex(p=>p.isPointInFill({x,y})) : -1;
  const blockAt=(position:XY)=>{
    const [x,y]=world(view,size,position);
    if (!contains(map.window,x,y)) return;
    const ctx=canvas.current!.getContext("2d")!;
    ctx.save();ctx.resetTransform();
    const block=map.heat.find(b=>contains(b.box,x,y) && ctx.isPointInPath(b.path,x,y,"evenodd"));
    ctx.restore();
    return block?.values;
  };
  const hit=(position:XY)=>{
    const ctx=canvas.current!.getContext("2d")!;
    const [x,y]=world(view,size,position);
    if (mark && selectedPin && distance(selectedPin,[x,y])*view.scale<7) return selectedSite;
    if (showMatchPins(matches,theme,view.scale)) {
      const pin=hitMatchPin(map,matches,[x,y],view.scale,mark ? selected : undefined);
      if (pin) return pin;
    }
    // Use the smallest containing outline where a unit sits within a larger site.
    ctx.save();ctx.resetTransform();
    const found=map.sites.findLast(s=>contains(s.box,x,y) && ctx.isPointInPath(s.path,x,y,"evenodd"));
    ctx.restore();
    return found;
  };
  const reset=(next:Tool="pan")=>{
    setTool(next);setBox([]);setPolygon([]);setIssue("");setHover(undefined);setPeek(undefined);
  };
  const pointers=useRef(new Map<number,XY>());
  const drag=useRef<{start:XY;view:View;pinch?:number;dragged:boolean}|null>(null);
  function down(e:PointerEvent<HTMLCanvasElement>) {
    if (e.button!==0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setPeek(undefined);
    const pos=local(e);
    const active=pointers.current;
    active.set(e.pointerId,pos);
    const [a,b]=active.values();
    if (active.size===1) drag.current={start:pos,view,dragged:false};
    if (active.size===2) drag.current={start:centre(a,b),view,dragged:true,pinch:Math.max(1,distance(a,b))};
    setHover(undefined);
  }
  function pointerMove(e:PointerEvent<HTMLCanvasElement>) {
    const pos=local(e),start=drag.current;
    if (!start || !pointers.current.has(e.pointerId)) {
      if (e.pointerType!=="mouse" || tool!=="pan") return;
      const facet=facetAt(pos);
      if (facet>=0) { setHover({text:facetLabel(roof,facet),at:pos});return; }
      const site=hit(pos);
      const level=site && site.row.id===selected ? levelAt(pos) : undefined;
      if (heat) {
        const block=blockAt(pos);
        setHover({text:block ? "Block "+blockSummary(block) : "No mapped block",at:pos});
        return;
      }
      const percent=site && themePercent?.[site.row.id];
      const sewer=site && sewerMatches?.[site.row.id];
      const crossing=site && utilityMatches?.[site.row.id];
      const water=site && drainageMatches?.[site.row.id];
      const suffix=water ? " · "+drainageSummary(water,query) : crossing ? " · "+crossingSummary(crossing) : sewer ? " · "+sewerLocations(sewer) : percent==null ? "" : theme==="photos" ? " · "+format(percent,"%",2)+" shared" :
        " · "+query.planningCode+" "+format(percent,"%",2);
      const label=site && linked && site.row.id===selected ? addressParts(linked.name).street : site?.label;
      setHover(level??(label ? {text:label+suffix,at:pos} : undefined));
      return;
    }
    pointers.current.set(e.pointerId,pos);
    const [a,b]=pointers.current.values();
    if (!start.dragged && distance(pos,start.start)<4) return;
    start.dragged=true;
    if (tool==="box") setBox(bounds(world(start.view,size,start.start),world(start.view,size,pos)));
    if (tool!=="pan") return;
    const [x,y]=start.pinch && b ? centre(a,b) : pos;
    const v=start.pinch && b ? zoom(distance(a,b)/start.pinch,start.start,start.view) : start.view;
    setView({...v,x:v.x-(x-start.start[0])/v.scale,y:v.y-(y-start.start[1])/v.scale});
  }
  function up(e:PointerEvent<HTMLCanvasElement>,cancel=false) {
    const pos=local(e),start=drag.current;
    pointers.current.delete(e.pointerId);
    drag.current=null;
    const [another]=pointers.current.values();
    if (another) {
      drag.current={view,start:another,dragged:true};
      return;
    }
    if (!start || cancel) { setBox([]);return; }
    const point=world(start.view,size,pos);
    if (tool==="box") {
      const a=map.invert(world(start.view,size,start.start)),b=map.invert(point);
      if (Math.abs(start.start[0]-pos[0])<4 || Math.abs(start.start[1]-pos[1])<4) { setBox([]);return; }
      move({view: start.view});
      changeArea([Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])].map(fixed).join(","),null);
      reset();
    } else if (!start.dragged && tool==="polygon") {
      if (polygon.length>2 && distance(screen(view,size,polygon[0]),pos)<12) finish();
      else if (polygon.length<64) { setIssue("");setPolygon([...polygon,point]); }
    } else if (!start.dragged) {
      const facet=facetAt(pos);
      if (facet>=0) { roof.pick(facet);return; }
      const site=hit(pos);
      const level=site && site.row.id===selected ? levelAt(pos) : undefined;
      if (level) setHover(level);
      else if (site) {
        move({view,fittedSites});
        pick(heat && linked && site.row.id===selected ? linked.id : site.addressId);
      } else if (heat) setPeek({value:blockAt(pos),view});
    }
  }
  function finish() {
    const ring=JSON.stringify(polygon.map(p=>map.invert(p).map(fixed)));
    try { regionRing({polygon:ring}); }
    catch { setIssue("Edges cross or repeat. Undo a vertex and try again.");return; }
    move({view});
    changeArea(null,ring);reset();
  }
  const scale=[1,2,5,10,20,50,100,200,500,1000,2000].filter(n=>n*view.scale<=Math.min(96,size.width/2-88)).at(-1)??1;
  const anchor=selectedPin && screen(view,size,selectedPin);
  const readout=hover?.sample!=null && (hover.sample!==selected || !detail.show("grid") || !detail.terrain.data) ? undefined : hover;
  const marker=readout ?? (selectedSite && anchor && !inspecting && !(reviews && showPoints) ? {
    text:linked ? addressParts(linked.name).street : selectedSite.label,
    at:!mark ? screen(view,size,[(selectedSite.box.left+selectedSite.box.right)/2,selectedSite.box.top]) : anchor} : undefined);
  // A label stands above its mark. Where it would lie over the drawing tools it stands above them too, on a longer stem.
  const lift=marker && Math.abs(marker.at[0]-size.width/2)<DRAW.across ? Math.max(0,marker.at[1]-22+DRAW.above-size.height) : 0;
  const outline=area.map(p=>screen(view,size,p));

  return <div className={styles.map}>
    <canvas ref={canvas} tabIndex={0} style={{cursor:tool!=="pan" ? "crosshair" : hover ? "pointer" : "grab"}}
      aria-label="Mooroolbark sites. Use arrows to move and plus or minus to zoom. Choose an address in Results."
      onPointerDown={down} onPointerMove={pointerMove} onPointerUp={e=>up(e)} onPointerLeave={e=>{if(e.pointerType==="mouse") setHover(undefined);}}
      onPointerCancel={e=>up(e,true)} onKeyDown={e=>{
        if (e.key==="Escape") reset();
        else if (e.key==="Enter" && polygon.length>=3) finish();
        else if (e.key==="+" || e.key==="=" || e.key==="-") setView(zoom(e.key==="-" ? .6 : 1.65));
        else if (e.key.startsWith("Arrow")) {
          e.preventDefault();
          const dx=e.key==="ArrowRight"?1:e.key==="ArrowLeft"?-1:0;
          const dy=e.key==="ArrowUp"?-1:e.key==="ArrowDown"?1:0;
          setView({...view,x:view.x+dx*75/view.scale,y:view.y+dy*75/view.scale});
        }
      }}/>
    {(detailVisible || paths.length>0 || outline.length>0) && <svg className={styles.overlay} aria-hidden="true">
      {detailVisible && <SelectedDetail layers={detail} project={([x,y])=>screen(view,size,map.project([x,y]))}/>}
      {paths.length>0 && <g ref={facets} stroke="white" strokeWidth=".75" data-facet={roof.active}>
        <FacetPaths paths={paths} result={roof}/>
      </g>}
      {outline.length>0 && <g>
        <path d={"M"+outline.map(p=>p.join(",")).join("L")+(outline.length>2 ? "Z" : "")}
          stroke="#1c1a45" strokeWidth="2" strokeDasharray="5 3" fill="#ffd21f38"/>
        {tool!=="pan" && outline.map(([x,y],i)=><circle key={i} cx={x} cy={y} r={4} fill="#1c1a45"/>)}
      </g>}
    </svg>}
    {reviews && query.photoReview && tool==="pan" && <PhotoPoints reviews={reviews} query={query}
      map={map} view={view} size={size} zoom={setView} visible={showPoints} toggle={()=>setShowPoints(v=>!v)}/>}
    {heat && <div className={styles.mode} role="group" aria-label="2018 block map">
      {(["heat","trees"] as const).map(key=><button key={key} aria-pressed={heatMetric===key}
        onClick={()=>changeQuery({heatMetric:key==="trees" ? key : null})}>{blockScales[key].label}</button>)}
    </div>}
    {inspecting && <div className={styles.blockPeek} role="status">
      <div>{inspecting.value ? <>
        <strong>Block {inspecting.value.code}</strong><span>{blockSummary(inspecting.value)}</span>
        <button onClick={()=>{setPeek(undefined);filterBlock(inspecting.value!.code);}}>Find sites in this block</button>
      </> : <strong>No mapped block here</strong>}</div>
      <button aria-label="Close block details" onClick={()=>setPeek(undefined)}><X/></button>
    </div>}
    {canClip && <div className={styles.mode} role="group" aria-label="Area display">
      <button aria-pressed={!clipped} onClick={()=>toggleClips(false)}>Whole sites</button>
      <button aria-pressed={clipped} onClick={()=>toggleClips(true)}>Clipped areas</button>
    </div>}
    <div className={styles.zoom}>
      <button onClick={()=>setView(zoom(1.8))} aria-label="Zoom in" title="Zoom in"><Plus/></button>
      <button onClick={()=>setView(zoom(1/1.8))} aria-label="Zoom out" title="Zoom out"><Minus/></button>
      <button onClick={()=>setView(base)} aria-label="Fit district" title="Fit district"><Focus/></button>
      {coverage && <button onClick={()=>setView(coverage)}
        aria-label={fitLabel} title={fitLabel}>
        {theme==="photos" ? <Images/> : <Scan/>}
      </button>}
      <button onClick={()=>selectedSite && setView(close)} disabled={!selectedSite}
        aria-label="Zoom to selected site" title="Zoom to selected site"><Crosshair/></button>
    </div>
    <div className={styles.draw} role="group" aria-label="Select an area">
      <button aria-pressed={tool==="pan"} onClick={()=>reset()} aria-label="Pan map" title="Pan"><MousePointer2/></button>
      <button aria-pressed={tool==="box"} onClick={()=>reset("box")} aria-label="Draw a box" title="Draw a box"><SquareDashed/></button>
      <button aria-pressed={tool==="polygon"} onClick={()=>reset("polygon")} aria-label="Draw a polygon" title="Draw a polygon"><Pentagon/></button>
      {tool==="pan" && area.length>0 && <button aria-label="Clear area" title="Clear area" onClick={()=>changeArea(null,null)}><X/></button>}
    </div>
    {marker && tool==="pan" && marker.at[0]>0 && marker.at[1]>0 && marker.at[0]<size.width && marker.at[1]<size.height &&
      <div className={styles.pin} data-map-reading={readout?.sample} style={{left:Math.min(size.width-96,Math.max(96,marker.at[0])),top:Math.max(75,marker.at[1]-lift),"--lift":lift+"px"} as CSSProperties}>{marker.text}
        {!readout && heat && pinBlock && <span className={styles.pinHeat}>{heatMetric==="trees" ?
          "Block trees "+format(pinBlock.treePercent,"%") : "Block "+excess(pinBlock.excessC)}</span>}
      </div>}
    {tool!=="pan" && <div className={styles.hint} role="status">
      {issue || (tool==="box" ? "Drag to select sites" : "Tap corners, then finish")}
      {tool==="polygon" && <>
        <button title="Undo" aria-label="Undo vertex" disabled={!polygon.length} onClick={()=>{setIssue("");setPolygon(polygon.slice(0,-1));}}><Undo2/></button>
        <button title="Finish" aria-label="Finish polygon" disabled={polygon.length<3} onClick={finish}><Check/></button>
      </>}
      <button aria-label="Cancel drawing" onClick={()=>reset()}><X/></button>
    </div>}
    {overlay.pending && <div className={styles.hint} role="status">Drawing clipped areas…</div>}
    {overlay.error && <div className={styles.hint} role="alert">Clips unavailable <button onClick={overlay.retry}>Retry</button></div>}
    <div className={styles.scale}>{scale} m<i style={{width:scale*view.scale}}/></div>
    <div className={styles.north}>N<span>➤</span></div>
    <div className={styles.attribution}>Vicmap © State of Victoria{heat ? " · Cooling and Greening Melbourne 2018" : lineSource ?
      (!lineSource.layer.startsWith("vic_") && " · "+lineSource.provider) :
      theme==="drainage" && selection?.drainageIndex ? " · "+selection.drainageIndex.provider :
      theme==="sewer" && selection?.sewerArchive ? " · "+selection.sewerArchive.provider :
        <> · Microsoft{data.release.study && " · Melbourne Water"}</>}</div>
  </div>;
}
