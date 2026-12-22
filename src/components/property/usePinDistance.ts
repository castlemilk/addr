import { useEffect, useMemo } from "react";
import type { FeatureCollection } from "geojson";
import { Marker, type LayerSpecification, type Map as MapLibreMap } from "maplibre-gl";
import type { Centre } from "@/lib/elevation";
import type { Address } from "@/lib/geo-engine";
import type { SitePinCheck } from "@/lib/pin-check";
import { pinDistance } from "@/lib/address-matches";
import { usePropertyMapLayer } from "./usePropertyMapLayer";

const source="property-pin-distance";
const blue="#17539a";
const layers:LayerSpecification[]=[
  {id:"pin-distance-points",source,type:"circle",filter:["!=","kind","gap"],
    paint:{"circle-radius":["match",["get","kind"],"vicmap",8,5],"circle-stroke-width":2,
      "circle-color":["match",["get","kind"],"address","#d43b29","vicmap",blue,"#fff"],
      "circle-stroke-color":["match",["get","kind"],"edge",blue,"#fff"]}},
];

type Point=[number,number];
function geometry(address:Address,check:SitePinCheck) {
  const edge=check.nearestEdge;
  if(!edge)return;
  const other=check.vicmapAlternative?.address;
  const pin:Point=[address.lon,address.lat];
  const end:Point=[edge.lon,edge.lat];
  const alt:Point|undefined=other && [other.lon,other.lat];
  const data:FeatureCollection={type:"FeatureCollection",features:[
    {type:"Feature",properties:{kind:"gap"},geometry:{type:"LineString",coordinates:[pin,end]}},
    {type:"Feature",properties:{kind:"address"},geometry:{type:"Point",coordinates:pin}},
    {type:"Feature",properties:{kind:"edge"},geometry:{type:"Point",coordinates:end}},
  ]};
  if(alt)data.features.push({type:"Feature",properties:{kind:"vicmap"},geometry:{type:"Point",coordinates:alt}});
  return {data,pin,end,alt};
}

// The local pin remains selected. No comparison features enter the lot,
// scan, rooftop or editing sources, and these labels never intercept clicks.
export function usePinDistance(map:MapLibreMap|null,address?:Address|null,check?:SitePinCheck,target?:Centre) {
  const layer=useMemo(()=>address && check ? geometry(address,check) : undefined,[address,check]);
  const credit=address?.state==="NSW" ? "NSW Spatial Services" : "Vicmap Property © State of Victoria";
  usePropertyMapLayer(map,layer?.data,source,layers,credit,"over",{colour:blue});

  // Moving a label for a different parcel must not recenter the user's map.
  useEffect(()=>{
    if(!map || !layer || !check)return;
    const {pin,end,alt}=layer;
    const label=(text:string,point:Point,alternate=false)=>{
      const element=document.createElement("span");
      element.className="map-pin-distance";
      element.textContent=text;
      element.setAttribute("aria-hidden","true");
      element.dataset.pinLabel=alternate ? "vicmap" : "edge";
      return new Marker({element,offset:alternate ? [0,24] : [0,0]}).setLngLat(point).addTo(map);
    };
    const midpoint:Point=[(pin[0]+end[0])/2,(pin[1]+end[1])/2];
    const distance=label(pinDistance(check.edgeDistanceM),midpoint);
    const alternate=alt && label("Vicmap pin",alt,true);
    let offset=24;
    const measure=()=>{
      const a=map.project(pin),b=map.project(end);
      distance.getElement().hidden=Math.hypot(a.x-b.x,a.y-b.y)<112;
      if(alt && alternate) {
        const projected=map.project(alt);
        const near=Math.hypot(a.x-projected.x,a.y-projected.y)<20;
        const title=near ? "Pins overlap" : "Vicmap pin";
        if(alternate.getElement().textContent!==title)alternate.getElement().textContent=title;

        // At street scale the caption can cover most of a short measurement.
        // Keep it beyond both pin markers, opposite the projected line.
        const toward=near && target ? map.project([target.lon,target.lat]) : b;
        const below=near ? toward.y<=a.y : projected.y>=a.y;
        const dy=near ? a.y-projected.y : 0;
        const next=Math.round(below ? Math.max(0,dy)+26 : Math.min(0,dy)-26);
        if(next!==offset) {
          alternate.setOffset([0,next]);
          offset=next;
        }
      }
    };
    measure();
    map.on("move",measure);
    return ()=>{
      map.off("move",measure);
      distance.remove();
      alternate?.remove();
    };
  },[map,layer,check,target]);
  return !!layer;
}
