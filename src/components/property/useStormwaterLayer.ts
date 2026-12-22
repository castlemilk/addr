import { useEffect, useMemo, type RefObject } from "react";
import { Popup, type LayerSpecification, type Map as MapLibreMap, type MapMouseEvent } from "maplibre-gl";
import type { DrainRecord } from "@/lib/stormwater";
import type { Centre } from "@/lib/elevation";
import { drainColours, drainShapes, gapLabel, labelOf, recordOf } from "@/lib/stormwater-view";
import { usePropertyMapLayer } from "./usePropertyMapLayer";
import type { DrainControl } from "./useStormwater";

const source="city-stormwater";
const layers:LayerSpecification[]=[
  {id:"city-search",source,type:"line",filter:["==","kind","search"],
    paint:{"line-color":"#375780","line-width":1.8,"line-dasharray":[2,2]}},
  {id:"city-pipe-casing",source,type:"line",filter:["==","kind","pipes"],
    paint:{"line-color":"white","line-width":6}},
  {id:"city-pipes",source,type:"line",filter:["==","kind","pipes"],
    paint:{"line-color":drainColours.pipes,"line-width":3}},
  {id:"city-active-pipe",source,type:"line",filter:["all",["==","kind","pipes"],["==","selected",true]],
    paint:{"line-color":drainColours.selected,"line-width":4}},
  {id:"city-pits",source,type:"circle",filter:["==","kind","pits"],
    paint:{"circle-color":drainColours.pits,"circle-radius":["interpolate",["linear"],["zoom"],15,3.5,19,6.5],
      "circle-stroke-width":1.7,"circle-stroke-color":drainColours.rim}},
  {id:"city-nearest",source,type:"circle",filter:["==","kind","target"],
    paint:{"circle-color":"transparent","circle-radius":11,"circle-stroke-width":3,"circle-stroke-color":drainColours.selected}},
  {id:"city-active-pit",source,type:"circle",filter:["all",["==","kind","pits"],["==","selected",true]],
    paint:{"circle-color":drainColours.selected,"circle-radius":8,"circle-stroke-width":2,"circle-stroke-color":"white"}},
];

export function pickDrain(map:MapLibreMap,event:MapMouseEvent,control?:DrainControl) {
  if(!control?.visible?.length || !map.getLayer("city-pits"))return false;
  const {x,y}=event.point;
  const hits=map.queryRenderedFeatures([[x-4,y-4],[x+4,y+4]],{layers:["city-pits","city-pipes"]});
  const id=hits[0]?.properties?.key;
  if(!id || !control.visible.some(f=>recordOf(f).key===id))return false;
  control.select(id);
  return true;
}

function popupFor(map:MapLibreMap,pin:Centre,a:DrainRecord) {
  const node=document.createElement("div");
  node.className="map-drain-info";
  node.dataset.drainPopup=a.key;
  const title=document.createElement("strong");
  title.textContent=labelOf(a);
  const detail=document.createElement("span");
  detail.textContent=gapLabel(a.distanceM)+" from pin";
  node.append(title,detail);
  const point:[number,number]=[a.nearestLon,a.nearestLat];
  // Keep the label on the far side of the gap. The full record lives in
  // the panel, so a keyboard user can keep stepping through its list.
  const above=map.project(point).y<=map.project([pin.lon,pin.lat]).y;
  return new Popup({anchor:above ? "bottom" : "top",offset:17,focusAfterOpen:false,
    className:"map-inspection map-drain-popup"}).setLngLat(point).setDOMContent(node).addTo(map);
}

function frame(map:MapLibreMap,coordinates:number[][],record:boolean) {
  const xs=coordinates.map(pt=>pt[0]),ys=coordinates.map(pt=>pt[1]);
  const {clientWidth:w,clientHeight:h}=map.getCanvas();
  const margin=Math.min(record ? 174 : 130,Math.min(w,h)*(record ? .26 : .19));
  const camera=map.cameraForBounds([[Math.min(...xs),Math.min(...ys)],[Math.max(...xs),Math.max(...ys)]],
    {padding:margin,bearing:map.getBearing(),maxZoom:record ? 20 : 18.6});
  if(camera)map.easeTo({...camera,duration:350});
}

export function useStormwaterLayer(map:MapLibreMap|null,control:DrainControl|undefined,
  pin:Centre|undefined,popupRef:RefObject<Popup|null>) {
  const {visible,selected,request,summary}=control ?? {};
  const shapes=useMemo(()=>pin && visible && summary ? drainShapes(pin,summary.radiusM,visible,selected) : undefined,
    [pin,visible,summary,selected]);
  usePropertyMapLayer(map,shapes,source,layers,"City of Melbourne · CC BY 4.0","over",{colour:drainColours.selected,radius:14});
  useEffect(()=>{
    if(!map || !shapes || !request || !pin)return;
    if(selected) {
      popupRef.current?.remove();
      if(request.view==="record"){
        frame(map,[[pin.lon,pin.lat],[selected.nearestLon,selected.nearestLat]],true);
      }
      const opened=popupFor(map,pin,selected);
      popupRef.current=opened;
      return ()=>{
        opened.remove();
        if(popupRef.current===opened)popupRef.current=null;
      };
    }
    if(request.view!=="fit")return;
    popupRef.current?.remove();
    const circle=shapes.features[0].geometry;
    if(circle.type!=="LineString")return;
    frame(map,circle.coordinates,false);
  },[map,shapes,request,pin,selected,popupRef]);
  return !!(selected || (shapes && request?.view==="fit"));
}
