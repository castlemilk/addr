import { useEffect } from "react";
import type { FeatureCollection, Geometry } from "geojson";
import type { GeoJSONSource, LayerSpecification, Map as MapLibreMap } from "maplibre-gl";

// Resend only the new data to a retained source. Reinstall the whole group
// after a style switch, even when the base imagery is still loading.
export function usePropertyMapLayer(
  map:MapLibreMap|null,data:FeatureCollection|undefined,source:string,
  layers:LayerSpecification[],attribution:string,position:"under"|"over",gap?:{colour:string;radius?:number},
) {
  const line=gap && data?.features.find(f=>f.properties?.kind==="gap")?.geometry;
  useMapGap(map,line,source,gap?.colour,gap?.radius);
  useEffect(()=>{
    if(!map)return;
    if(!data){
      for(const layer of layers) if(map.getLayer(layer.id)) map.removeLayer(layer.id);
      if(map.getSource(source)) map.removeSource(source);
      return;
    }
    let installed:GeoJSONSource|undefined;
    let painting=false;
    function paint(){
      if(!map || !data || painting) return;
      const prior=map.getSource(source) as GeoJSONSource|undefined;
      if(prior && prior===installed && layers.every(l=>map.getLayer(l.id)))return;
      if(!map.isStyleLoaded() && !map.getSource("selected-property-evidence"))return;
      const style=map.getStyle();
      if(!style?.layers)return;
      painting=true;
      try{
        if(!prior){
          map.addSource(source,{type:"geojson",data,tolerance:0,attribution});
          installed=map.getSource(source) as GeoJSONSource;
        } else if(installed!==prior){
          installed=prior;
          prior.setData(data);
        }
        const before=position==="under" ? style.layers.find(l=>
          ("source" in l && (l.source==="selected-property-evidence" || l.source==="city-stormwater")) || l.id==="real-roof-3d")?.id : undefined;
        for(const layer of layers)if(!map.getLayer(layer.id))map.addLayer(layer,before);
      } finally {
        painting=false;
      }
    }
    paint();
    map.on("styledata",paint);
    map.on("idle",paint);
    return ()=>{map.off("styledata",paint);map.off("idle",paint);};
  },[map,data,source,layers,attribution,position]);
}

// A line on the terrain can disappear under a 3D roof or tree. Keep the
// measured endpoints in the source and draw their connector with the map
// labels, behind the pins. MapLibre projects both heights on every new view.
export function useMapGap(map:MapLibreMap|null,gap:Geometry|undefined,source:string,colour?:string,radius=7,dash="6 4") {
  useEffect(()=>{
    if(!map || !colour)return;
    if(gap?.type!=="LineString" || gap.coordinates.length!==2)return;
    const [[x1,y1],[x2,y2]]=gap.coordinates;
    const ns="http://www.w3.org/2000/svg";
    const svg=document.createElementNS(ns,"svg");
    svg.dataset.mapGap=source;
    svg.setAttribute("aria-hidden","true");
    const halo=document.createElementNS(ns,"path"),line=document.createElementNS(ns,"path");
    halo.setAttribute("stroke","white");
    halo.setAttribute("stroke-width","5");
    line.setAttribute("stroke",colour);
    line.setAttribute("stroke-width","2.5");
    // Two of these can start at one pin, so they differ by more than colour.
    line.setAttribute("stroke-dasharray",dash);
    svg.append(halo,line);
    map.getCanvas().after(svg);
    let last="";
    const draw=()=>{
      const a=map.project([x1,y1]),b=map.project([x2,y2]);
      const dx=b.x-a.x,dy=b.y-a.y,length=Math.hypot(dx,dy);
      // End just outside the target ring. Shorter gaps fit under the pins.
      const d=Number.isFinite(length) && length>radius+8
        ? `M${a.x} ${a.y}L${b.x-radius*dx/length} ${b.y-radius*dy/length}` : "";
      if(d===last)return;
      halo.setAttribute("d",d);
      line.setAttribute("d",d);
      last=d;
    };
    draw();
    map.on("render",draw);
    return ()=>{map.off("render",draw);svg.remove();};
  },[map,gap,source,colour,radius,dash]);
}
