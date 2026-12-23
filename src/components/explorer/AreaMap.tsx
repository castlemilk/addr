import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { Focus, Minus, Plus } from "lucide-react";
import { addressParts, format } from "@/lib/explorer/display";
import type { AreaRow } from "@/lib/explorer/types";

const initial = { x:0, y:0, zoom:1 };
type Site = { row: AreaRow; x:number; y:number };
function projection(rows:AreaRow[], width:number, height:number) {
  if (!rows.length || width<100 || height<140) return { scale:1,points:[] };
  const left = Math.min(...rows.map(r=>r.lon)), right = Math.max(...rows.map(r=>r.lon));
  const top = Math.max(...rows.map(r=>r.lat)), bottom = Math.min(...rows.map(r=>r.lat));
  const east=111320*Math.cos((top+bottom)/2*Math.PI/180);
  const k=Math.min((width-80)/Math.max(100,(right-left)*east),(height-110)/Math.max(100,(top-bottom)*111320));
  return { scale:k, points:rows.map(row=>({row,x:width/2+(row.lon-(left+right)/2)*east*k,
    y:(height-18)/2+((top+bottom)/2-row.lat)*111320*k})) };
}

export default function AreaMap({ rows, matches, selected, onSelect,unit,marker,caption }: {
  rows:AreaRow[]; matches:AreaRow[]; selected?:AreaRow; onSelect:(row:AreaRow)=>void; unit:string;
  marker?:(row:AreaRow)=>string;
  caption?:(row:AreaRow)=>string | undefined;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size,setSize] = useState({ width:520,height:465 });
  const [hover,setHover] = useState<Site>();
  const {width,height}=size;
  const [view,setView]=useState(initial);
  const gesture=useRef<{x:number;y:number;start:typeof initial;moved:boolean} | null>(null);
  const base=useMemo(()=>projection(rows,width,height),[rows,width,height]);
  const points=useMemo(()=>{
    if (view.zoom===1) return base.points;
    const visible:Site[]=[];
    for (const site of base.points) {
      const x=width/2+(site.x-width/2-view.x*width)*view.zoom;
      const y=height/2+(site.y-height/2-view.y*height)*view.zoom;
      if (x>=0 && y>=0 && x<=width && y<=height) visible.push({row:site.row,x,y});
    }
    return visible;
  },[base,width,height,view]);
  const scale=base.scale*view.zoom;
  const active=useMemo(()=>new Set(matches.map(r=>r.id)),[matches]);
  const focus=hover && active.has(hover.row.id) ? hover : points.find(p=>p.row.id===selected?.id);
  const metres=[500000,200000,100000,50000,20000,10000,5000,2000,1000,500,200,100,50,20,10,5,2,1,.5,.2].find(m=>m*scale<91) ?? .1;
  const high=useMemo(()=>{
    const raw=matches.map(m=>m.value??0).sort((a,b)=>a-b);
    return raw[Math.floor(raw.length*.95)] || 1;
  },[matches]);
  const zoom = (factor:number) => {
    setHover(undefined);
    const next=Math.max(1,Math.min(64,view.zoom*factor));
    const site=selected && base.points.find(item=>item.row.id===selected.id);
    if (next===1) setView(initial);
    else if (site && factor>1 && (view.zoom===1 || !focus)) {
      setView({zoom:next,x:site.x/width-.5,y:site.y/height-.5});
    } else setView({...view,zoom:next});
  };
  useEffect(()=>{
    if (!canvas.current) return;
    const observer = new ResizeObserver(([e])=>setSize({width:e.contentRect.width,height:e.contentRect.height}));
    observer.observe(canvas.current);
    return ()=>observer.disconnect();
  },[]);
  useEffect(()=>{
    const target=canvas.current;
    // Keep thousands of tiny marker draws off the page's WebGL queue. Each
    // colour is one canvas path and hovering only moves the DOM highlight.
    const context=target?.getContext("2d",{willReadFrequently:true});
    if (!target || !context) return;
    const dpr=Math.min(2,window.devicePixelRatio||1);
    target.width=Math.round(width*dpr);target.height=Math.round(height*dpr);
    context.scale(dpr,dpr);
    context.strokeStyle="#dcdcec";context.lineWidth=1;
    const step=Math.max(32,metres*scale);
    context.beginPath();
    for(let x=width/2%step;x<width;x+=step){context.moveTo(x,18);context.lineTo(x,height-45);}
    for(let y=height/2%step;y<height-45;y+=step){context.moveTo(18,y);context.lineTo(width-18,y);}
    context.stroke();
    const radius=points.length>7000 ? 1.35 : points.length>1000 ? 1.9 : 3.1;
    const bins=new Map<string,Path2D>();
    for (const {row,x,y} of points) {
      const included=active.has(row.id);
      const intensity=1+Math.round(5*Math.max(0,Math.min(1,(row.value??0)/high)));
      const colour=!included ? "#a8c6bf94" : marker?.(row) ?? "rgba(0,110,96,"+(.4+intensity*.1)+")";
      const r=included ? (marker && matches.length<120 ? 3.5 : radius) : .65*radius;
      let bin=bins.get(colour);
      if (!bin) {bin=new Path2D();bins.set(colour,bin);}
      bin.moveTo(x+r,y);
      bin.arc(x,y,r,0,Math.PI*2);
    }
    // Draw muted context first so a single matching pin is still visible.
    if (bins.has("#a8c6bf94")) {
      context.fillStyle="#a8c6bf94";context.fill(bins.get("#a8c6bf94")!);
      bins.delete("#a8c6bf94");
    }
    bins.forEach((points,colour)=>{context.fillStyle=colour;context.fill(points);});
  },[width,height,points,active,high,metres,scale,marker,matches.length]);
  function nearest(event:PointerEvent<HTMLCanvasElement>) {
    const rect=event.currentTarget.getBoundingClientRect();
    const x=event.clientX-rect.left,y=event.clientY-rect.top;
    let result:Site|undefined;
    let best=event.pointerType==="touch" ? 24**2 : 12**2;
    for(const site of points) {
      const d=(site.x-x)**2+(site.y-y)**2;
      if (d<best && active.has(site.row.id)) {best=d;result=site;}
    }
    return result;
  }
  return <div className="ex-area-map">
    <canvas ref={canvas} aria-label="Map of recorded addresses. The address table provides the same results."
      data-zoomed={view.zoom>1} style={{touchAction:view.zoom>1 ? "none" : "pan-y"}}
      onPointerDown={e=>{
        if (!e.isPrimary || e.button!==0) return;
        gesture.current={x:e.clientX,y:e.clientY,start:view,moved:false};
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={e=>{
        if (!e.isPrimary) return;
        const drag=gesture.current;
        if (!drag) { if(e.pointerType!=="touch") setHover(nearest(e)); return; }
        const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
        if (!drag.moved && Math.hypot(dx,dy)<6) return;
        drag.moved=true;
        setHover(undefined);
        if (view.zoom===1) return;
        const clip=(n:number)=>Math.max(-.5,Math.min(.5,n));
        setView({zoom:view.zoom,x:clip(drag.start.x-dx/(width*view.zoom)),y:clip(drag.start.y-dy/(height*view.zoom))});
      }}
      onPointerCancel={()=>{gesture.current=null;}}
      onPointerLeave={()=>setHover(undefined)}
      onPointerUp={e=>{
        if (!e.isPrimary || !gesture.current) return;
        const site=!gesture.current.moved && nearest(e);
        gesture.current=null;
        if(site) {setHover(undefined);onSelect(site.row);}
      }}/>
    <div className="ex-zoom">
      <button type="button" aria-label="Zoom in" disabled={view.zoom>=64} onClick={()=>zoom(2)}><Plus size={17}/></button>
      <button type="button" aria-label="Zoom out" disabled={view.zoom===1} onClick={()=>zoom(.5)}><Minus size={17}/></button>
      <button type="button" aria-label="Fit area" disabled={view.zoom===1} onClick={()=>setView(initial)}><Focus size={17}/></button>
    </div>
    <span className="ex-compass">N<br/>↑</span>
    {focus && <><i className="ex-map-dot" style={{left:focus.x,top:focus.y,backgroundColor:marker?.(focus.row)}}/>
      <span className="ex-map-label" style={{left:Math.max(125,Math.min(width-125,focus.x)),top:Math.max(101,focus.y-13)}}>
        <span>{addressParts(focus.row.name).street}</span><b>{caption?.(focus.row) ?? format(focus.row.value,unit)}</b>
      </span></>}
    <div className="ex-scale">{metres>=1000 ? format(metres/1000,"km") : format(metres,"m")}<i style={{width:metres*scale}}/></div>
    {!marker && <span className="ex-key"><i/>Matches <i/>Other sites</span>}
  </div>;
}
