import { useEffect,useRef } from "react";
import { Marker,type Map as PropertyMap } from "maplibre-gl";
import { homePath,useHomes } from "@/lib/homes/client";
import { above,type At } from "@/lib/homes/pins";
import { featurePopup } from "./featurePopup";

/** A price where each home for sale stands. Only homes linked to an address on addr have a place on the map. */
export default function HomePins({map,chosen}:{map:PropertyMap;chosen?:At|null}) {
  const {data}=useHomes(),pins=useRef<{marker:Marker;at:At}[]>([]);
  useEffect(()=>{
    let popup:ReturnType<typeof featurePopup>|undefined;
    const made=(data?.homes??[]).flatMap(home=>{
      if (!home.at) return [];
      const button=document.createElement("button");
      button.type="button";
      button.className="map-home-pin";
      button.textContent=home.price.length>18 ? "For sale" : home.price;
      button.setAttribute("aria-label",home.street+", for sale, "+home.price);
      const {lat,lon}=home.at;
      button.onclick=event=>{
        event.stopPropagation();
        const panel=document.createElement("div"),link=document.createElement("a");
        panel.className="map-feature-info";
        for (const [tag,text] of [["strong",home.street],["p",home.price+(home.status==="under-offer" ? ", under offer" : "")]]) {
          const line=document.createElement(tag);
          line.textContent=text;
          panel.append(line);
        }
        link.href=homePath(home.id);
        link.textContent="See this home";
        panel.append(link);
        popup?.remove();
        popup=featurePopup(panel,16).setLngLat([lon,lat]).setDOMContent(panel).addTo(map);
      };
      return [{marker:new Marker({element:button,anchor:"bottom",offset:above(home.at)}).setLngLat([lon,lat]).addTo(map),at:home.at}];
    });
    pins.current=made;
    return ()=>{ popup?.remove();pins.current=[];made.forEach(({marker})=>marker.remove()); };
  },[map,data]);
  useEffect(()=>{ for (const {marker,at} of pins.current) marker.setOffset(above(at,chosen)); },[map,data,chosen]);
  return null;
}
