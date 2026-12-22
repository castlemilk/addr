import { useEffect, useRef, useState, type ReactNode } from "react";
import { useSearchParams } from "next/navigation";
import { changeQuery } from "@/lib/explorer/display";
import {
  ChevronsLeftRight, Columns2, Crosshair, Maximize2, Minimize2, Minus, Navigation2,
  Plus, RefreshCw, RotateCcw, Scan, ScanLine, ScanSearch, TriangleAlert,
} from "lucide-react";
import type { Kind } from "@/lib/history/types";
import { camera, PhotoImage, PhotoThumbnail, type Comparison, type PhotoView, type usePhotoPair } from "./PhotoImages";
import ui from "./history.module.css";

type Pair = ReturnType<typeof usePhotoPair>;
type Drag = {id:number; x:number; y:number; cx:number; cy:number; pan:boolean; touch:boolean; moved:boolean};

function DateControls({panel,dates,position,paired,choose,pair}:{
  panel:Comparison;dates:string[];position:number;paired:boolean;choose:(value:number,paired?:boolean)=>void;pair:Pair;
}) {
  const date=(index:0|1)=>{
    const value=index===0 ? 100 : 0;
    return <button type="button" className={ui.date} onClick={()=>choose(value)}
      aria-pressed={!paired && position===value} title={"View "+dates[index]+" alone"}>
      {pair.state==="ready" && <PhotoThumbnail panel={panel} index={index}/>}
      {dates[index]}
    </button>;
  };
  return <fieldset disabled={pair.state!=="ready"} className={ui.scrub} aria-label="Photo dates"
    onKeyDown={event=>{
      const keys=["ArrowLeft","ArrowRight","Home","End"];
      if (!keys.includes(event.key)) return;
      const options=Array.from(event.currentTarget.querySelectorAll("button"));
      const index=options.indexOf(event.target as HTMLButtonElement);
      if (index<0) return;
      event.preventDefault();
      const next=event.key==="Home" ? 0 : event.key==="End" ? options.length-1 :
        (index+(event.key==="ArrowLeft" ? -1 : 1)+options.length)%options.length;
      options[next].focus();
      options[next].click();
    }}>
    {date(0)}
    <div className={ui.modes}>
      <button type="button" aria-pressed={!paired && position>0 && position<100}
        title="Centre the divider" onClick={()=>choose(50)} aria-label="Split view">
        <ChevronsLeftRight size={18}/><span>Split</span>
      </button>
      <button type="button" aria-pressed={paired} title="Show both photos at the same scale"
        onClick={()=>choose(50,true)} aria-label="Side by side">
        <Columns2 size={18}/><span>Side by side</span><span className={ui.short}>Pair</span>
      </button>
    </div>
    {date(1)}
  </fieldset>;
}

export default function PhotoCompare({panel,dates,address,credits,pair,active,view,move,reset,flags,flag,edges,outline,partial,startReview,children}:{
  address:string;credits:ReactNode;
  panel:Comparison;dates:string[];pair:Pair;active?:Kind;view:PhotoView;move:(view:PhotoView)=>void;reset:()=>void;
  flags:boolean;flag:(on:boolean)=>void;edges:boolean;outline:(on:boolean)=>void;partial:boolean;startReview?:()=>void;children?:ReactNode;
}) {
  const {bounds,frame}=panel;
  const host=useRef<HTMLDivElement>(null);
  const viewer=useRef<HTMLDivElement>(null);
  const dialog=useRef<HTMLDialogElement>(null);
  const sources=useRef<HTMLDetailsElement>(null);
  const toggle=useRef<HTMLButtonElement>(null);
  const drag=useRef<Drag|null>(null);
  // Keep the inline space while the dialog is open so Esc never moves the page.
  const [inlineHeight,expand]=useState(0);
  const expanded=inlineHeight>0;
  const [viewport,size]=useState({width:720,height:490});
  const layout=useSearchParams().get("photoView");
  const paired=layout==="pair";
  const [draft,dragTo]=useState<number>();
  const slide=draft ?? (layout && /^(?:100|[1-9]?\d)$/.test(layout) ? Number(layout) : 50);
  const [shade,mask]=useState(true);
  const ready=pair.state==="ready";
  const changes=panel.centres.length>0;

  useEffect(()=>{
    const el=host.current;
    if (!el) return;
    if (expanded) {
      dialog.current?.showModal();
      toggle.current?.focus({preventScroll:true});
    }
    const fit=()=>{
      const {clientWidth:width,clientHeight:height}=el;
      if (width && height) size({width,height});
    };
    fit();
    const observer=new ResizeObserver(fit);
    observer.observe(el);
    return ()=>observer.disconnect();
  },[expanded]);

  // On a portrait screen stack the views. Both panes keep the same camera,
  // including after a zoom, a review jump, or an orientation change.
  const stack=paired && viewport.width<viewport.height*1.1;
  const width=paired && !stack ? (viewport.width-2)/2 : viewport.width;
  const height=stack ? (viewport.height-2)/2 : viewport.height;
  const lens=camera(panel,view,width,height);
  const {ratio,w,h,centreX,centreY}=lens;
  const scaleWidth=viewport.width<375 ? 44 : 84;
  const distance=[1000,500,200,100,50,25,10,5,2,1,.5].find(n=>n/(frame.step*ratio)<=scaleWidth)??.25;
  const canPan=view.zoom>1 || !!view.overlap || view.point!=null;
  const pan=(cx:number,cy:number)=>{
    const limit=(n:number,start:number,extent:number)=>Math.min(start+extent,Math.max(start,n));
    move({...view,centre:[limit(cx,bounds.left,bounds.width),limit(cy,bounds.top,bounds.height)]});
  };
  const percentAt=(clientX:number)=>{
    const rect=host.current?.getBoundingClientRect();
    return rect?.width ? Math.round(Math.max(0,Math.min(1,(clientX-rect.left)/rect.width))*100) : 50;
  };
  // Keep the route shareable without writing a new address on every drag frame.
  const choose=(value:number,both=false)=>{
    changeQuery({photoView:both ? "pair" : value===50 ? null : String(value)},true);
    dragTo(undefined);
  };
  const fitLot=()=>{reset();choose(50,paired);};
  const zoom=(factor:number)=>{
    const next=Math.max(1,Math.min(4,view.zoom*factor));
    if (next===1 && (!canPan || view.zoom===1)) fitLot();
    else move({...view,zoom:next,centre:next===1 && !view.overlap && view.point==null ? undefined : view.centre});
  };
  const share=slide+"% "+dates[0]+", "+(100-slide)+"% "+dates[1];
  const resetView=()=>{reset();choose(50);flag(false);outline(false);mask(true);};
  const draw={panel,camera:lens,point:view.point,ready,fail:pair.fail,active,flags,shade,edges};
  const labelWidth=viewport.width<410 ? 69 : 116;
  const controls=<div className={ui.tools}>
    {ready && <>
      <span className={ui.scale}><Navigation2 size={14} fill="currentColor"/> N
        <i style={{width:distance/(frame.step*ratio)}}/>{distance} m</span>
      {partial && <button className={ui.focus} type="button" aria-pressed={!!view.overlap}
        onClick={()=>{reset();move({zoom:1,overlap:!view.overlap});choose(50,paired);}}>
        <Crosshair size={16}/>{view.overlap ? "Show lot" : "Zoom to overlap"}</button>}
      <div className={ui.zoom}>
        <button type="button" aria-label="Zoom in" title="Zoom in" onClick={()=>zoom(1.5)} disabled={view.zoom>=4}><Plus size={19}/></button>
        <button type="button" aria-label="Zoom out" title="Zoom out" onClick={()=>zoom(1/1.5)} disabled={!canPan}><Minus size={19}/></button>
        <button type="button" aria-label="Fit lot" title="Fit lot" onClick={fitLot}><Scan size={18}/></button>
      </div>
    </>}
    {(ready || expanded) && <button className={ui.expand} ref={toggle} type="button" aria-label={expanded ? "Close full screen" : "Full screen"}
      title={expanded ? "Close full screen (Esc)" : "Full screen"}
      onClick={()=>expanded ? dialog.current?.close() : expand(viewer.current?.offsetHeight??0)}>
      {expanded ? <Minimize2 size={18}/> : <Maximize2 size={18}/>}
    </button>}
  </div>;
  const content=<div ref={viewer} className={ui.photos} data-expanded={expanded}>
    {expanded ? <div className={ui.reviewBar}>
      <div className={ui.identity}>
        <strong>{address}</strong>
        <details ref={sources} onBlur={e=>{
          if (!e.currentTarget.contains(e.relatedTarget)) e.currentTarget.open=false;
        }}>
          <summary>Sources</summary>
          {credits}
        </details>
      </div>
      {children}
      {startReview && ready && <div className={ui.steps}>
        <button className={ui.begin} type="button" onClick={startReview}><ScanSearch size={18}/>Start review</button>
      </div>}
    </div> : null}
    <div className={ui.stage}>
    <div className={ui.canvas} ref={host} data-pair={pair.state} data-pan={canPan}
      data-layout={stack ? "stack" : paired ? "pair" : "single"}
      role="group" aria-label="Photo comparison map" tabIndex={canPan && ready ? 0 : undefined}
      onKeyDown={e=>{
        if (!canPan || e.target!==e.currentTarget || !["ArrowLeft","ArrowRight","ArrowDown","ArrowUp"].includes(e.key)) return;
        e.preventDefault();
        pan(centreX+(e.key==="ArrowLeft" ? -1 : e.key==="ArrowRight" ? 1 : 0)*w/5,
          centreY+(e.key==="ArrowUp" ? -1 : e.key==="ArrowDown" ? 1 : 0)*h/5);
      }}
      onPointerDown={e=>{
        if (!e.isPrimary || e.button || !ready || (e.target as Element).closest("button")) return;
        const left=e.currentTarget.getBoundingClientRect().left;
        const moveMap=canPan && (paired || slide===0 || slide===100 || Math.abs(e.clientX-left-width*slide/100)>24);
        if (!moveMap && paired) return;
        const touch=e.pointerType==="touch";
        drag.current={id:e.pointerId,x:e.clientX,y:e.clientY,cx:centreX,cy:centreY,pan:moveMap,touch,moved:false};
        e.currentTarget.setPointerCapture(e.pointerId);
        if (!moveMap && !touch) dragTo(percentAt(e.clientX));
      }} onPointerMove={e=>{
        const start=drag.current;
        if (!start || start.id!==e.pointerId || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
        const dx=e.clientX-start.x,dy=e.clientY-start.y;
        if (!start.pan && !start.moved && start.touch && Math.abs(dx)<Math.max(5,Math.abs(dy))) return;
        start.moved=true;
        if (start.pan) pan(start.cx-dx*ratio,start.cy-dy*ratio);
        else dragTo(percentAt(e.clientX));
      }} onPointerUp={e=>{
        const start=drag.current;
        if (start?.id===e.pointerId && !start.pan) choose(percentAt(e.clientX));
      }} onLostPointerCapture={()=>{drag.current=null;dragTo(undefined);}}>
      <PhotoImage {...draw} position={paired ? 100 : slide} label={paired ? dates[0] : "Registered aerial views. "+share}/>
      {paired && <PhotoImage {...draw} position={0} label={dates[1]}/>}
      {!ready ? <div className={ui.message} role={pair.state==="error" ? "alert" : "status"}>
        {pair.state==="error" ? <>
          <TriangleAlert size={28}/><b>Photo pair unavailable</b>
          <p>Both registered images must load before you can compare them.</p>
          <button type="button" onClick={pair.retry}><RefreshCw size={16}/>Retry photos</button>
        </> : <><ScanLine size={28}/><b>Loading both dates…</b></>}
      </div> : <>
        {dates.map((date,i)=>(paired || (i ? 100-slide : slide)*width/100>labelWidth) &&
          <span key={date} className={ui.stamp} data-side={i} aria-hidden>
            <span>{date.slice(0,-4)}</span>{date.slice(-4)}
          </span>)}
      </>}
      {!paired && <div className={ui.line} data-end={slide===0 || slide===100} style={{left:slide+"%"}}>
        <span aria-hidden><ChevronsLeftRight size={23}/></span>
        <input type="range" min={0} max={100} step={1} aria-label="Compare photo dates" aria-valuetext={share}
          disabled={!ready} value={slide} onChange={e=>choose(e.currentTarget.valueAsNumber)}
          onKeyDown={e=>{
            if (e.shiftKey && (e.key==="ArrowLeft" || e.key==="ArrowRight")) {
              e.preventDefault();
              choose(Math.min(100,Math.max(0,slide+(e.key==="ArrowRight" ? 10 : -10))));
            }
          }}/>
      </div>}
    </div>
    {controls}
    </div>
    <DateControls panel={panel} dates={dates} position={slide} paired={paired} choose={choose} pair={pair}/>
    {!expanded && children}
    <div className={ui.legend}>
      <label><input type="checkbox" checked={flags && changes} disabled={!changes || !ready} onChange={()=>flag(!flags)}/><i/>Differences</label>
      <label><input type="checkbox" checked={shade && !!panel.excluded} disabled={!panel.excluded || !ready} onChange={()=>mask(!shade)}/><i/>Dark or bright</label>
      <label><input type="checkbox" checked={edges} disabled={!ready} onChange={()=>outline(!edges)}/>Outlines</label>
      <button type="button" onClick={resetView}><RotateCcw size={15}/>Reset view</button>
    </div>
  </div>;
  return <>
    {expanded ? <div aria-hidden style={{height:inlineHeight}}/> : content}
    <dialog ref={dialog} className={ui.lightbox} aria-label={"Aerial photo comparison for "+address} onCancel={event=>{
      if (sources.current?.open) {
        event.preventDefault();
        sources.current.open=false;
      }
    }} onClose={()=>{
      expand(0);
      requestAnimationFrame(()=>toggle.current?.focus({preventScroll:true}));
    }}>{expanded && content}</dialog>
  </>;
}
