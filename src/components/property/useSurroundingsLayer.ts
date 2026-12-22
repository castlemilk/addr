import { useEffect, useMemo } from "react";
import { Marker, type LayerSpecification, type Map as MapLibreMap, type MapMouseEvent } from "maplibre-gl";
import type { SitePinCheck } from "@/lib/pin-check";
import type { Centre } from "@/lib/elevation";
import { searchScale } from "@/lib/geodesy";
import { contextColour, contextItem, contextKey, contextMeasure, contextShapes, contextStyle } from "@/lib/surroundings-view";
import { usePropertyMapLayer } from "./usePropertyMapLayer";
import type { SurroundingsControl } from "./useSurroundings";

const source="vicmap-surroundings";
const layers:LayerSpecification[]=[
  {id:"nearby-parcels",source,type:"fill",filter:["==","group","parcels"],
    paint:{"fill-color":contextStyle.parcels.colour,"fill-opacity":["case",["get","atPin"],.17,.04]}},
  {id:"nearby-casements",source,type:"fill",filter:["==","group","casements"],
    paint:{"fill-color":"#c99039","fill-opacity":.18}},
  {id:"nearby-edges",source,type:"line",filter:["!=","group","lines"],
    paint:{"line-color":["case",["==",["get","group"],"parcels"],contextStyle.parcels.colour,contextStyle.casements.colour],
      "line-width":["case",["get","atPin"],2.5,1.25],"line-opacity":.94}},
  {id:"nearby-lines",source,type:"line",filter:["==","group","lines"],
    paint:{"line-color":contextStyle.lines.colour,"line-width":2.4,"line-dasharray":[4,1.6]}},
  {id:"nearby-active",source,type:"line",filter:["==","selected",true],
    paint:{"line-color":contextColour,"line-width":4.5}},
];

const measureSource="vicmap-distance";
const measureLayers:LayerSpecification[]=[
  {id:"vicmap-distance-end",source:measureSource,type:"circle",filter:["==","kind","target"],
    paint:{"circle-color":"#fff","circle-stroke-color":contextColour,"circle-radius":4,"circle-stroke-width":2.5}},
];
// Keep the single-source property credit intact so MapLibre can deduplicate
// it when the site measurement and this overlay are both visible.
const credit="Vicmap Transport and Vicmap Property © State of Victoria · CC BY 4.0";

// Only pick drawn strokes. Clicking a building or the interior of a lot still
// has to work when a whole block is covered by background polygons.
export function pickContext(map:MapLibreMap,event:MapMouseEvent,control?:SurroundingsControl) {
  if(!control?.visible?.length || !map.getLayer("nearby-edges"))return false;
  const {x,y}=event.point;
  const hits=map.queryRenderedFeatures([[x-3,y-3],[x+3,y+3]],{layers:["nearby-lines","nearby-edges"]});
  const key=hits[0]?.properties?.key;
  if(!key || !control.visible.some(f=>contextKey(contextItem(f))===key))return false;
  control.select(key);
  return true;
}

export function useSurroundingsLayer(map:MapLibreMap|null,control:SurroundingsControl|undefined,
  pin?:Centre,check?:SitePinCheck) {
  const otherPin=check?.vicmapAlternative?.address;
  const edge=check?.nearestEdge;
  const {visible,request,summary,selected}=control ?? {};
  const data=useMemo(()=>visible && contextShapes(visible,selected),[visible,selected]);
  const measure=useMemo(()=>contextMeasure(pin,selected),[pin,selected]);
  usePropertyMapLayer(map,data,source,layers,credit,"under");
  usePropertyMapLayer(map,measure?.data,measureSource,measureLayers,credit,"over",{colour:contextColour,radius:6.5});
  useEffect(()=>{
    if(!map || !measure)return;
    const {start,end,label}=measure;
    const element=document.createElement("span");
    element.dataset.vicmapDistance="";
    element.className="map-pin-distance";
    element.setAttribute("aria-hidden","true");
    element.textContent=label;
    const marker=new Marker({element}).setLngLat([(start[0]+end[0])/2,(start[1]+end[1])/2]).addTo(map);
    const update=()=>{
      const a=map.project(start),b=map.project(end);
      const boundary=edge && map.project([edge.lon,edge.lat]);
      const clash=boundary && Math.hypot(boundary.x-a.x,boundary.y-a.y)>=112 &&
        Math.abs(b.x-boundary.x)/2<79 && Math.abs(b.y-boundary.y)/2<30;
      element.hidden=!!clash || Math.hypot(a.x-b.x,a.y-b.y)<105;
    };
    update();
    map.on("move",update);
    return ()=>{map.off("move",update);marker.remove();};
  },[map,measure,edge]);
  const fit=!!(request?.fit && data && (!request.key || selected));
  useEffect(()=>{
    if(!map || !fit || !pin || !summary || (selected && (measure || selected.relation!=="nearby")))return;
    const {lon,lat}=pin;
    const {clientWidth:w,clientHeight:h}=map.getCanvas();
    const padding=Math.min(125,Math.min(w,h)*.16);
    const bearing=map.getBearing();
    const {metresLon,metresLat}=searchScale([lon,lat,lon,lat]);
    const x=summary.radiusM/metresLon,y=summary.radiusM/metresLat;
    // Long roads can extend far past this neighbourhood. Fit the search
    // circle and any visible comparison pin, not the whole transport line.
    const peer=otherPin ?? pin;
    // A circle has the same extent after rotation. Rotating its enclosing
    // square instead can push an otherwise detailed view below zoom 17.
    const within=Math.hypot((peer.lon-lon)/x,(peer.lat-lat)/y)<=1;
    const camera=map.cameraForBounds([
      [Math.min(lon-x,peer.lon),Math.min(lat-y,peer.lat)],
      [Math.max(lon+x,peer.lon),Math.max(lat+y,peer.lat)],
    ],{padding,bearing:within ? 0 : bearing});
    if(camera)map.easeTo({...camera,bearing,duration:350});
  },[map,fit,request,pin,summary,otherPin,selected,measure]);
  return fit;
}
