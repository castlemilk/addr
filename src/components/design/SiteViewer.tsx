import { useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { Box, Check, ChevronDown, Layers2, Layers3, Map as MapIcon, Minus, PencilRuler, Plus, RotateCcw, Undo2, X } from "lucide-react";
import { contains, roofOutlet, snapOutlet, type XY } from "@/lib/design/geometry";
import { communityKeys, flowKeys, insideLine, isCommunity, layers, planningKeys, recordKey, serviceKeys, shadeKeys, type Layer } from "@/lib/design/layers";
import { drawScene, pickRecord, type Drawing, type PickPath } from "@/lib/design/render";
import { crossingPaths, fitSketch, home, projection, recordAnchor, scaleBarMetres, type Camera, type View } from "@/lib/design/scene";
import type { RecordLine } from "@/lib/design/types";
import { ringArea } from "@/lib/scene-types";
import styles from "./design.module.css";

type Props = Omit<Drawing,"camera"|"cursor"|"invalid"> & {
  camera: Camera;
  onCamera: (camera:Camera)=>void;
  onPick: (record: RecordLine)=>void;
  onLayer: (layer: Layer)=>void;
  onNearby: ()=>void;
  onOutlet: (percent:number)=>void;
  disabled: Layer[];
  hasServices: boolean;
  onSketch: (points?: XY[])=>void;
  onSave: (points: XY[])=>void;
  validate: (p: XY[])=>string;
  onError: (message:string)=>void;
  warning: string;
  roofStatus: string;
  showProposal?: ()=>void;
  onStart: ()=>void;
  onExample: ()=>void;
};

const modes = [
  {view:"plan",title:"Plan",Icon:MapIcon},
  {view:"model",title:"3D",Icon:Box},
  {view:"cut",title:"Cutaway",Icon:Layers2},
] as const;
const distance = (a:XY,b:XY) => Math.hypot(a[0]-b[0],a[1]-b[1]);
const clamp = (v:number,low:number,high:number) => Math.max(low,Math.min(high,v));
type Drag = { id:number; start:XY; before:Camera; moved:boolean; outlet?:number; vertex?:number; points?:XY[] };

export default function SiteViewer(props:Props) {
  const {scene,camera,onCamera,onLayer,onPick,sketch,onSketch,onSave,onError,validate,footprint,hidden,disabled} = props;
  const canvas = useRef<HTMLCanvasElement>(null);
  const options = useRef<HTMLDetailsElement>(null);
  const picks = useRef<PickPath[]>([]);
  const drag = useRef<Drag | null>(null);
  const [size,setSize] = useState({width:0,height:0});
  const [cursor,setCursor] = useState<XY>();
  const [edit,setEdit] = useState<XY[]>();
  const [outletPreview,previewOutlet] = useState<XY>();
  const [canMove,setMove] = useState(false);
  const plan = camera.view==="plan";
  const editable = props.ground?.points??footprint;
  const { crowns, roofs, height } = props;
  const context = useMemo(()=>{
    const points = hidden.includes("roof") ? [] : roofs.flatMap(f=>f.corners);
    if (!hidden.includes("trees")) for (const tree of crowns) {
      for (const face of tree.faces) points.push(...face.corners);
    }
    if (footprint.length) {
      const top = Math.max(...footprint.map(scene.height))+height;
      for (const [x,y] of footprint) points.push([x,y,top]);
    }
    return points;
  },[scene,hidden,crowns,roofs,height,footprint]);
  const {records,selected} = props;
  const anchors = useMemo(()=>records.flatMap(r=>{
    if (r.relation!=="nearby" || !(isCommunity(r) || recordKey(r)===selected)) return [];
    const point = recordAnchor(scene,r);
    return point ? [point] : [];
  }),[records,scene,selected]);
  const target=camera.fitLine && plan && selected ? records.find(r=>recordKey(r)===selected) : undefined;
  const crossing=useMemo(()=>target && insideLine(target) ? crossingPaths(scene,target) : [],[scene,target]);
  const lens = useMemo(()=>projection(scene,size,camera,context,anchors,crossing),[scene,size,camera,context,anchors,crossing]);
  const invalid = !!edit && !!validate(edit);
  useLayoutEffect(()=>{
    const element = canvas.current!;
    const observer = new ResizeObserver(([entry]) => {
      const {width,height} = entry.contentRect;
      setSize({width,height});
    });
    observer.observe(element);
    return ()=>observer.disconnect();
  },[]);
  useLayoutEffect(()=>{
    const ground = props.ground && edit ? {...props.ground,points:edit,shapes:[],moving:true} : props.ground;
    picks.current = drawScene(canvas.current!,{...props,camera:lens,outlet:outletPreview??props.outlet,
      footprint:ground ? footprint : edit??footprint,ground,cursor,invalid});
  },[props,lens,edit,outletPreview,footprint,cursor,invalid]);
  useEffect(()=>{
    const close = (event: globalThis.PointerEvent) => {
      if (options.current?.open && !options.current.contains(event.target as Node)) options.current.open = false;
    };
    document.addEventListener("pointerdown",close);
    return ()=>document.removeEventListener("pointerdown",close);
  },[]);

  function zoom(factor:number) {
    const scale = clamp(camera.zoom*factor,.6,6);
    onCamera({...camera,zoom:scale,x:camera.x*scale/camera.zoom,y:camera.y*scale/camera.zoom});
  }
  function mode(view: View) {
    if (view===camera.view) return;
    onCamera(plan || view==="plan" ? home(scene,view) : {...camera,view});
  }
  function pos(e: PointerEvent<HTMLCanvasElement>): XY {
    const box = e.currentTarget.getBoundingClientRect();
    return [e.clientX-box.left,e.clientY-box.top];
  }
  function nearEdge(p:XY) {
    if (!plan || !props.outlet || !footprint.length) return;
    const percent = snapOutlet(footprint,lens.flat(p));
    const edge = roofOutlet(footprint,percent);
    if (edge && distance(lens.point(edge.point),p)<15) return percent;
  }
  function picked(p:XY) {
    if (!plan || sketch || (props.outlet && !props.ground) || !editable.length) return;
    const index = editable.findIndex(v=>distance(lens.point(v),p)<12);
    if (index>=0) return index;
    if (contains([[editable]],lens.flat(p))) return -1;
  }
  function start(e:PointerEvent<HTMLCanvasElement>) {
    if (!e.isPrimary || e.button!==0) return;
    const start = pos(e);
    e.currentTarget.setPointerCapture(e.pointerId);
    const vertex = picked(start);
    // A vertex on the roof edge must still move the surface, not its outlet.
    const outlet = vertex==null ? nearEdge(start) : undefined;
    drag.current = {id:e.pointerId,start,before:camera,moved:false,outlet,vertex};
  }
  function move(e:PointerEvent<HTMLCanvasElement>) {
    if (!e.isPrimary) return;
    const p = pos(e), action = drag.current;
    if (!action || e.pointerId!==action.id) {
      if (sketch) setCursor(lens.flat(p));
      else setMove(nearEdge(p)!=null || picked(p)!=null || !!pickRecord(picks.current,p));
      return;
    }
    if (distance(p,action.start)<3 && !action.moved) return;
    action.moved = true;
    const dx = p[0]-action.start[0], dy = p[1]-action.start[1], prev = action.before;
    if (action.outlet!=null) {
      action.outlet = snapOutlet(footprint,lens.flat(p));
      previewOutlet(roofOutlet(footprint,action.outlet)?.point);
    } else if (action.vertex!=null) {
      action.points = editable.map((v,i)=>i===action.vertex || action.vertex===-1 ?
        [v[0]+dx/lens.scale,v[1]-dy/lens.scale] : v);
      setEdit(action.points);
    } else if (plan || e.shiftKey) {
      onCamera({...prev,x:prev.x+dx,y:prev.y+dy});
    } else onCamera({...prev,yaw:prev.yaw+dx*.39,elevation:clamp(prev.elevation+dy*.28,24,80)});
  }
  function release(e:PointerEvent<HTMLCanvasElement>) {
    const action = drag.current;
    if (!action || e.pointerId!==action.id) return;
    drag.current = null;
    setEdit(undefined);
    if (action.outlet!=null) {
      previewOutlet(undefined);
      props.onOutlet(action.outlet);
      return;
    }
    if (action.points) { onSave(action.points); return; }
    if (action.moved || action.vertex!=null) return;
    const p = pos(e);
    if (sketch) {
      if (sketch.length>=3 && distance(p,lens.point(sketch[0]))<13) { onSave(sketch); return; }
      const point = lens.flat(p);
      if (!contains(scene.frame.lots,point)) { onError("Choose a corner inside the site."); return; }
      if (sketch.length===64) { onError("Finish the outline at 64 corners."); return; }
      onSketch([...sketch,point]);
    } else {
      const record = pickRecord(picks.current,p);
      if (record) onPick(record);
    }
  }
  const scaleM = scaleBarMetres(lens.scale);
  const actionLabel = sketch ? props.ground ? "Mark the surface corners, then finish." : "Click each corner. Select the first corner to finish." :
    plan && props.ground ? "Drag the surface or a corner" :
    plan && props.outlet ? "Drag the outlet or tap a roof edge" :
    plan ? footprint.length ? "Drag the footprint or a corner" : "Drag to pan" : "Drag to orbit · Shift + drag to pan";
  const legend = (Object.keys(layers) as Layer[]).filter(key=>![...serviceKeys,...communityKeys].some(k=>k===key) &&
    !([ ...shadeKeys, ...planningKeys, ...flowKeys ].some(k=>k===key) && disabled.includes(key)));
  return <div className={styles.viewer} onKeyDown={e=>{
    if (e.key==="Escape") {
      if (options.current?.open) options.current.open = false;
      else if (sketch) onSketch(undefined);
    }
  }}>
    <div className={styles.tools}>
      <div className={styles.modes} role="group" aria-label="Map view">
        {modes.map(({view,title,Icon})=><button key={view} type="button" aria-pressed={view===camera.view}
          disabled={(view!=="plan" && (!!sketch || !scene.grid)) || (view==="cut" && !props.hasServices)} onClick={()=>mode(view)}>
          <Icon size={15}/>{title}
        </button>)}
      </div>
      <details ref={options} className={styles.options}>
        <summary aria-label="Layers"><Layers3 size={16}/><span>Layers</span><ChevronDown size={13}/></summary>
        <div className={styles.menu}>
          {legend.map(key=><label key={key}>
            <input type="checkbox" checked={!hidden.includes(key) && !disabled.includes(key)}
              disabled={disabled.includes(key)} onChange={()=>onLayer(key)}/>
            <span>{layers[key].label}</span><i style={{background:layers[key].colour}}/>
          </label>)}
          {props.hasServices && <label><input type="checkbox" checked={props.nearby} onChange={props.onNearby}/>Nearby services</label>}
        </div>
      </details>
    </div>
    <div className={styles.viewport}>
      <canvas ref={canvas} tabIndex={0} aria-label="Interactive site. Use arrow keys to move, plus and minus to zoom, Home to reset."
        style={{cursor:sketch ? "crosshair" : canMove ? "pointer" : "grab"}}
        onPointerDown={start} onPointerMove={move} onPointerUp={release} onPointerLeave={()=>setCursor(undefined)}
        onPointerCancel={()=>{ drag.current = null; setEdit(undefined); previewOutlet(undefined); }}
        onKeyDown={e=>{
          const key = e.key;
          if (key==="Enter" && sketch) onSave(sketch);
          else if (key==="Backspace" && sketch) onSketch(sketch.slice(0,-1));
          else if (key==="+" || key==="=") zoom(1.25);
          else if (key==="-") zoom(.8);
          else if (key==="Home") onCamera(home(scene,camera.view));
          else if (key.startsWith("Arrow")) {
            const dx = key==="ArrowRight" ? 1 : key==="ArrowLeft" ? -1 : 0;
            const dy = key==="ArrowUp" ? 1 : key==="ArrowDown" ? -1 : 0;
            onCamera(plan || e.shiftKey ? {...camera,x:camera.x+dx*22,y:camera.y-dy*22} :
              {...camera,yaw:camera.yaw+dx*10,elevation:clamp(camera.elevation+dy*6,24,80)});
          } else return;
          e.preventDefault();
        }}/>
      <div className={styles.compass} aria-hidden="true" style={{transform:`rotate(${-lens.angle}rad)`}}>
        N<svg width="15" height="22" viewBox="0 0 15 22"><path d="M7.5 0 15 21 7.5 17 0 21Z" fill="currentColor"/></svg>
      </div>
      <div className={styles.scale}><i style={{width:scaleM*lens.scale}}/>{scaleM} m</div>
      <div className={styles.zoom}>
        <button type="button" aria-label="Zoom in" onClick={()=>zoom(1.25)}><Plus size={16}/></button>
        <button type="button" aria-label="Zoom out" onClick={()=>zoom(.8)}><Minus size={16}/></button>
        <button type="button" aria-label="Reset camera" onClick={()=>onCamera(home(scene,camera.view))}><RotateCcw size={15}/></button>
      </div>
      {lens.crossing && !sketch && !props.warning && !invalid ?
        <button type="button" className={styles.status+" "+styles.showSite} onClick={()=>onCamera(home(scene,"plan"))}>
          Show whole site
        </button> :
      <div className={styles.status} data-hint={!props.warning && !invalid && !sketch && !!scene.grid}>{props.warning || (invalid ? props.ground ? "Keep the surface inside the site" : "Keep the footprint inside the site" :
        sketch ? (sketch.length+" corners"+(sketch.length>=3 ? " · "+ringArea(sketch).toFixed(1)+" m²" : "")) :
        camera.view==="cut" ? "Service depth unknown" : !scene.grid ? "No complete terrain grid" : actionLabel)}</div>}
    </div>
    {records.some(isCommunity) && <div className={styles.mapCredit}>
      <span>Community mapping</span>
      <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap contributors</a>
    </div>}
    <div className={styles.actions}>
      {sketch ? <>
        <span>{actionLabel}</span>
        <button onClick={()=>onSketch(undefined)}><X size={15}/>Cancel</button>
        <button disabled={!sketch.length} onClick={()=>onSketch(sketch.slice(0,-1))}><Undo2 size={15}/>Undo</button>
        <button className={styles.primary} disabled={sketch.length<3} onClick={()=>onSave(sketch)}><Check size={16}/>Finish</button>
      </> : props.showProposal ? <>
        <span role="status">Existing site</span>
        <button className={styles.primary} onClick={props.showProposal}>Show proposal</button>
      </> : <>
        <span role="status">{!plan && props.roofStatus ? props.roofStatus : camera.view==="cut" ? actionLabel : scene.grid ? "Elevation in metres AHD" : "Plan only"}</span>
        {!footprint.length ? <button onClick={props.onExample}>Try 6 × 4 m</button> :
          <button onClick={()=>onCamera(fitSketch(scene,size,footprint))}>Fit sketch</button>}
        <button className={styles.primary} onClick={props.onStart}><PencilRuler size={16}/>{footprint.length?"Redraw":"Draw footprint"}</button>
      </>}
    </div>
  </div>;
}
