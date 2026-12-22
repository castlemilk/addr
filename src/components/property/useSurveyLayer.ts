import { useEffect, type RefObject } from "react";
import { LngLatBounds, Marker, type Map as MapLibreMap, type Popup } from "maplibre-gl";
import type { Centre } from "@/lib/elevation";
import type { Mark } from "@/lib/survey-marks";
import { featurePopup } from "./featurePopup";
import { heightLabel, method, type MapMarks } from "./SurveyMarks";

function markPopup(map:MapLibreMap,m:Mark) {
  const panel=document.createElement("div");
  panel.className="map-feature-info map-mark-info";
  const add=(text:string,tag="p",className="")=>{
    const node=document.createElement(tag);
    node.textContent=text;
    if (className) node.className=className;
    panel.append(node);
    return node;
  };
  add(m.name,"strong");
  const height=add(heightLabel(m)+" · "+m.heightAhdM+" m AHD");
  const technique=document.createElement("span");
  technique.className="mark-method";
  technique.textContent=" · "+method(m);
  height.append(technique);
  add(m.terrainAhdM==null ? "Estimated ground unavailable" : "Estimated ground "+m.terrainAhdM.toFixed(2)+" m AHD");
  add(m.groundToMarkM==null ? "Ground offset unknown" : "Reported ground to mark "+m.groundToMarkM+" m");
  add(m.distanceM.toFixed(1)+" m from pin · UFI "+m.ufi,"p","mark-distance");
  add("Vicmap Position · © State of Victoria","p","mark-credit");
  return featurePopup(panel,14).setMaxWidth("min(254px, calc(100cqw - 24px))")
    .setLngLat([m.lon,m.lat]).setDOMContent(panel).addTo(map);
}

// Keep the map and the keyboard-accessible list bound to the same UFI.
// Several distinct marks can occupy one screen pixel.
export function useSurveyLayer(map:MapLibreMap|null,control:MapMarks|undefined,pin:Centre|undefined,
  popupRef:RefObject<Popup|null>) {
  const {choose,request,data}=control ?? {};
  const visible=!!request;
  const mark=data?.marks.find(m=>m.ufi===request?.ufi);
  useEffect(()=>{
    if (!map || !data || !visible || !choose) return;
    const markers=data.marks.map(mark=>{
      const el=document.createElement("button");
      el.type="button";
      el.className="map-survey-point";
      el.dataset.markUfi=String(mark.ufi);
      el.title=mark.name+" · "+heightLabel(mark)+" · "+mark.heightAhdM+" m AHD · "+mark.distanceM.toFixed(1)+" m from pin";
      el.setAttribute("aria-label",el.title);
      el.onclick=e=>{
        e.stopPropagation();
        choose({ufi:mark.ufi});
      };
      return new Marker({element:el,subpixelPositioning:true}).setLngLat([mark.lon,mark.lat]).addTo(map);
    });
    return ()=>markers.forEach(marker=>marker.remove());
  },[map,visible,data,choose]);

  useEffect(()=>{
    if (!map || !pin || !data?.marks.length || !request) return;
    if (request.fit) {
      const bounds=new LngLatBounds().extend([pin.lon,pin.lat]);
      for (const m of data.marks) bounds.extend([m.lon,m.lat]);
      const canvas=map.getCanvas();
      const padding=Math.min(96,Math.min(canvas.clientWidth,canvas.clientHeight)*.22);
      popupRef.current?.remove();
      map.fitBounds(bounds,{padding,bearing:map.getBearing(),duration:350,maxZoom:19});
    } else if (mark) {
      popupRef.current?.remove();
      const selected=map.getContainer().querySelector<HTMLElement>(`[data-mark-ufi="${mark.ufi}"]`);
      selected?.setAttribute("aria-current","true");
      map.easeTo({center:[mark.lon,mark.lat],zoom:Math.max(18,map.getZoom()),duration:300});
      const opened=markPopup(map,mark);
      popupRef.current=opened;
      return ()=>{
        selected?.removeAttribute("aria-current");
        opened.remove();
        if (popupRef.current===opened) popupRef.current=null;
      };
    }
  },[map,pin,request,data,mark,popupRef]);

  // A restored selection and its address can arrive in one render. Only
  // a mark in this pin's verified search window may override the pin.
  return !!(mark || (request?.fit && data?.marks.length));
}
