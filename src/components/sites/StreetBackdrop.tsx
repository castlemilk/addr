import { useEffect, useMemo, useRef } from "react";
import { useSites } from "@/lib/sites/client";
import { district, paintDistrict, type Size, type View } from "@/lib/sites/map";

type Origin = {lon:number;lat:number};

/** Share the street and parcel drawing, keeping the active plan's coordinate frame. */
export default function StreetBackdrop({origin,photo=false,snapshot,bbox,size,view,retryClass}:{
  origin:Origin; photo?:boolean; snapshot?:string; bbox:string; size:Size; view:View; retryClass:string;
}) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const {lon,lat}=origin;
  const sites=useSites({snapshot,bbox,overview:"map",limit:1});
  const map=useMemo(()=>sites.data && district(sites.data,photo ? {lon,lat} : undefined),
    [sites.data,photo,lon,lat]);
  useEffect(()=>{
    const el=canvas.current,ctx=el?.getContext("2d",{alpha:false,willReadFrequently:true});
    if (!map || !el || !ctx || !size.width || !size.height) return;
    const [x,y]=map.project([lon,lat]);
    const ratio=Math.min(2,window.devicePixelRatio);
    const w=Math.round(size.width*ratio),h=Math.round(size.height*ratio);
    if (el.width!==w || el.height!==h) {el.width=w;el.height=h;}
    paintDistrict(ctx,map,{size,view:{x:x+view.x,y:y+view.y,scale:view.scale},
      theme:"planning",background:true,hidden:[],mark:false});
  },[lon,lat,map,size,view]);
  return <>
    {map && <canvas ref={canvas} aria-hidden data-streets=""/>}
    {sites.pending && photo && <span role="status" className={retryClass}>Loading streets…</span>}
    {sites.error && <button type="button" className={retryClass} onClick={sites.retry}>
      {photo ? "Streets unavailable · Retry" : "Street context unavailable · Retry"}
    </button>}
  </>;
}
