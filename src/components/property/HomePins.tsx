import { useEffect } from "react";
import { Marker,type Map as PropertyMap } from "maplibre-gl";
import { homePath,useHomes } from "@/lib/homes/client";
import { featurePopup } from "./featurePopup";

/** A price where each home for sale stands. Only homes linked to an address on addr have a place on the map. */
export default function HomePins({map}:{map:PropertyMap}) {
  const {data}=useHomes();
  useEffect(()=>{
    let popup:ReturnType<typeof featurePopup>|undefined;
    const pins=(data?.homes??[]).flatMap(home=>{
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
      return [new Marker({element:button,anchor:"bottom"}).setLngLat([lon,lat]).addTo(map)];
    });
    return ()=>{ popup?.remove();pins.forEach(pin=>pin.remove()); };
  },[map,data]);
  return null;
}
