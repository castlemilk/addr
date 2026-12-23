import { useEffect, useMemo, useRef, type RefObject } from "react";
import { LngLatBounds, Marker, type LngLatLike, type Popup, type LayerSpecification, type Map as MapLibreMap, type MapMouseEvent } from "maplibre-gl";
import type { Position } from "geojson";
import type { Address } from "@/lib/geo-engine";
import type { WaterAsset } from "@/lib/design/types";
import { hydroColours, hydroGeometry, inspectHydro, visibleWater, waterDistance, waterLabel, type HydroView } from "@/lib/design/hydro-view";
import { format } from "@/lib/explorer/display";
import { DETAIL_ZOOM } from "@/lib/map-estimates/types";
import { featurePopup } from "./featurePopup";
import type { MapWater } from "./HydroLayers";
import { useMapGap, usePropertyMapLayer } from "./usePropertyMapLayer";

const source="vicmap-hydro";
const layers:LayerSpecification[]=[
  {id:"hydro-water",type:"fill",source,filter:["==",["geometry-type"],"Polygon"],
    paint:{"fill-color":["get","colour"],"fill-opacity":["case",["get","selected"],.56,.38]}},
  {id:"hydro-casing",type:"line",source,filter:["all",["!=",["geometry-type"],"Point"],["!=",["get","group"],"connectors"]],
    paint:{"line-color":"#ffffff","line-opacity":.94,"line-width":5}},
  {id:"hydro-paths",type:"line",source,filter:["all",["!=",["geometry-type"],"Point"],["!=",["get","group"],"connectors"]],
    paint:{"line-color":["get","colour"],"line-width":["case",["get","selected"],4.5,2.75]}},
  {id:"hydro-connectors",type:"line",source,filter:["==",["get","group"],"connectors"],
    paint:{"line-color":["get","colour"],"line-width":["case",["get","selected"],4.5,2.75],"line-dasharray":[2.5,2]}},
];

// Hydro distances start on the registered site. Do not substitute the
// selected address pin or measure to the centre of a clipped feature.
function useSiteGap(map:MapLibreMap|null,row?:WaterAsset) {
  const line=row && row.distanceM>0 ? row.distanceLine : undefined;
  useMapGap(map,line,source,"#087a91",0,"2 4");
  useEffect(()=>{
    if(!map || !line || line.coordinates.length!==2 || !row)return;
    const [[x,y],[lon,lat]]=line.coordinates;
    const end=(a:number,b:number)=>{
      const element=document.createElement("span");
      element.className="map-water-end";
      element.setAttribute("aria-hidden","true");
      return new Marker({element,subpixelPositioning:true}).setLngLat([a,b]).addTo(map);
    };
    const markers=[end(x,y)];
    if(row.paths[0].type!=="Point")markers.push(end(lon,lat));
    const element=document.createElement("span");
    element.dataset.hydroDistance="";
    element.className="map-pin-distance";
    element.textContent=waterDistance(row.distanceM);
    element.setAttribute("aria-hidden","true");
    markers.push(new Marker({element}).setLngLat([(x+lon)/2,(y+lat)/2]).addTo(map));
    const update=()=>{
      const a=map.project([x,y]),b=map.project([lon,lat]);
      element.hidden=Math.hypot(a.x-b.x,a.y-b.y)<122;
    };
    update();
    map.on("move",update);
    return ()=>{
      map.off("move",update);
      markers.forEach(m=>m.remove());
    };
  },[map,row,line]);
}

export function useHydroLayer(map:MapLibreMap|null,control:MapWater|undefined,pin:Address|null|undefined,
  popup:RefObject<Popup|null>) {
  const {view,fit=0,select}=control??{};
  const data=useMemo(()=>view && hydroGeometry(view),[view]);
  usePropertyMapLayer(map,data,source,layers,"Vicmap Hydro © State of Victoria","under");
  useSiteGap(map,view?.selected);

  // On a pitched map the depth buffer can hide a hydrant under a tree crown.
  // Use georeferenced buttons for points so they also work from the keyboard.
  useEffect(()=>{
    if (!map || !view || !pin) return;
    const points:Marker[]=[];
    for (const row of visibleWater(view)) {
      const point=row.paths[0];
      if (!row.vicmap || point.type!=="Point") continue;
      const [lon,lat]=point.coordinates;
      const el=document.createElement("button");
      el.type="button";
      el.className="map-water-point";
      el.dataset.hydroPoint=String(row.vicmap.ufi);
      if(row===view.selected)el.setAttribute("aria-current","true");
      el.title=waterLabel(row)+" · "+waterDistance(row.distanceM)+" from site · UFI "+row.vicmap.ufi;
      el.setAttribute("aria-label",el.title);
      el.style.setProperty("--point",hydroColours[row.layer]);
      el.textContent=row.kind.slice(0,1);
      el.addEventListener("click",event=>{
        event.stopPropagation();
        popup.current?.remove();
        popup.current=recordPopup(map,[lon,lat],view,pin,row,select)??null;
      });
      points.push(new Marker({element:el,subpixelPositioning:true}).setLngLat([lon,lat]).addTo(map));
    }
    return ()=>{for (const point of points) point.remove();};
  },[map,view,pin,popup,select]);

  const lastFit=useRef(fit);
  const initialSite=useRef<string|undefined>(undefined);
  useEffect(()=>{
    if (!map || !pin || !view) return;
    const first=initialSite.current!==pin.uuid;
    initialSite.current=pin.uuid;
    // A link from the water-area search should include the mapped site,
    // even when the address pin is on the opposite side of a large lot.
    const atSite=first && view.distance===0 && view.layers.length===1 &&
      view.layers[0]==="waterbodies" && view.water.hydroArea?.features &&
      !new URLSearchParams(window.location.search).has("zoom") &&
      !new URLSearchParams(window.location.search).has("markUfi");
    const target=fit===lastFit.current ? view.selected : undefined;
    // Positive distances are framed together with the other active
    // measurements. Contacts and the explicit overview need whole features.
    if (target?.distanceLine || (!target && fit===lastFit.current && !atSite)) return;
    lastFit.current=fit;
    const bounds=new LngLatBounds();
    bounds.extend([pin.lon,pin.lat]);
    const add=([x,y]:Position)=>bounds.extend([x,y]);
    for (const row of target ? [target] : visibleWater(view)) {
      for (const g of row.paths) {
        if (g.type==="Point") add(g.coordinates);
        else if (g.type==="LineString") g.coordinates.forEach(add);
        else if (g.type==="Polygon") g.coordinates.forEach(r=>r.forEach(add));
        else g.coordinates.forEach(p=>p.forEach(r=>r.forEach(add)));
      }
    }
    const canvas=map.getCanvas();
    const padding=Math.min(96,Math.min(canvas.clientWidth,canvas.clientHeight)*.21);
    const bearing=map.getBearing();
    const camera=map.cameraForBounds(bounds,{padding,bearing,maxZoom:19.3});
    if (!camera) return;
    // On phones the standard margins alone can disable 3D detail. Reduce
    // them only when the complete feature bounds still fit at detail zoom.
    if (camera.zoom != null && camera.zoom<DETAIL_ZOOM && view.distance===0) {
      const tight=map.cameraForBounds(bounds,{padding:4,bearing,maxZoom:DETAIL_ZOOM});
      if (tight?.zoom != null && tight.zoom>=DETAIL_ZOOM) camera.zoom=DETAIL_ZOOM;
    }
    map.easeTo({...camera,duration:360});
  },[map,pin,view,fit]);
}

export function hydroPopup(map:MapLibreMap,event:MapMouseEvent,view:HydroView,address:{id:number;uuid:string},
  select?:MapWater["select"]) {
  const pick=layers.filter(l=>map.getLayer(l.id)).map(l=>l.id);
  if (!pick.length) return;
  const hits=map.queryRenderedFeatures(event.point,{layers:pick});
  const rows=visibleWater(view);
  const match=hits.map(h=>rows.find(r=>r.sourceId===h.properties.sourceId)).find(Boolean);
  if (match) return recordPopup(map,event.lngLat,view,address,match,select);
}

function recordPopup(map:MapLibreMap,at:LngLatLike,view:HydroView,address:{id:number;uuid:string},match:WaterAsset,select?:MapWater["select"]) {
  if (!match.vicmap) return;
  const panel=document.createElement("div");
  panel.className="map-feature-info";
  const line=(text:string,tag="p")=>{
    const el=document.createElement(tag);
    el.textContent=text;
    panel.append(el);
  };
  line(waterLabel(match),"strong");
  line("Vicmap Hydro · "+(match.distanceM===0 ? "Touches or overlaps site" : waterDistance(match.distanceM)+" from site"));
  if (match.sitePart?.features) line(format(match.sitePart.areaM2,"m²",2)+" on site in this record");
  line("UFI "+match.vicmap.ufi+" · PFI "+match.vicmap.pfi);
  line("Record created "+match.vicmap.created.slice(0,10));
  line(match.layer==="connectors" ? "Map link only. No physical asset confirmed." : "Depth and condition unknown.");
  if(select && match!==view.selected) {
    const button=document.createElement("button");
    const ufi=String(match.vicmap.ufi);
    button.type="button";
    button.textContent=match.distanceLine ? "Measure from site" : "Select feature";
    button.addEventListener("click",()=>select(ufi));
    panel.append(button,document.createElement("br"));
  }
  const link=document.createElement("a");
  link.textContent="Inspect in Vicmap Hydro";
  link.href=inspectHydro(address,view,match);
  panel.append(link);
  return featurePopup(panel,10).setLngLat(at).setDOMContent(panel).addTo(map);
}
