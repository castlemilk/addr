import { useEffect, useState, type RefObject } from "react";
import { Marker, type Map as PropertyMap, type LngLat } from "maplibre-gl";
import { ELEVATION_CREDIT, ELEVATION_SOURCE, ELEVATION_ZOOM, loadGround,
  type GroundGrid, type SiteElevation } from "@/lib/elevation";
import type { RealRoofLayer } from "@/lib/real-roof-layer";

type State = "loading" | "ready" | "unavailable" | "zoom";
const minZoom=16;

/** Keep the raster base and the custom mesh in one elevation release. Only the
 * camera window changes on a pan. Selection and the lot profile stay put. */
export function useMapTerrain(map:PropertyMap | null, roofs:RefObject<RealRoofLayer | null>,
  site:SiteElevation | undefined, threeD:boolean) {
  const [status,setStatus]=useState<State>("loading");
  const [attempt,setAttempt]=useState(0);
  const version=threeD ? site?.version : undefined;
  useEffect(()=>{
    if (!map || !version) return;
    const id="vicmap-ground-"+version;
    let disposed=false, applying=false;
    let request:AbortController | undefined;
    let previous:LngLat | null=null;
    let grid:GroundGrid | null=null;
    const clear=()=>{
      roofs.current?.setTerrain(null);
      if (map.getStyle() && map.getTerrain()?.source===id) map.setTerrain(null);
    };
    const attach=()=>{
      if (disposed || applying || !grid || !map.isStyleLoaded()) return;
      applying=true;
      try {
        if (!map.getSource(id)) {
          map.addSource(id,{
            type:"raster-dem",tileSize:256,encoding:"mapbox",
            minzoom:ELEVATION_ZOOM-2,maxzoom:ELEVATION_ZOOM,
            tiles:[window.location.origin+"/api/map/elevation?tile={z}/{x}/{y}&v="+version],
            attribution:'<a target="_blank" rel="noreferrer" href="'+ELEVATION_SOURCE+'">'+ELEVATION_CREDIT+"</a>",
          });
        }
        if (map.getTerrain()?.source!==id) {
          setStatus("loading");
          map.setTerrain({source:id,exaggeration:1});
          return;
        }
        // The DEM arrives after its source is registered. Installing absolute
        // heights while the map still draws at zero would lift whole streets.
        if (!map.isSourceLoaded(id)) return;
        roofs.current?.setTerrain(grid);
        setStatus("ready");
      } finally { applying=false; }
    };
    const update=()=>{
      if (disposed || applying) return;
      const here=map.getCenter();
      if (map.getZoom()<minZoom) {
        request?.abort();
        previous=null; grid=null; clear();setStatus("zoom");
        return;
      }
      if (previous && here.distanceTo(previous)<120) return;
      request?.abort();
      if (previous && here.distanceTo(previous)>320) { grid=null;clear(); }
      previous=here;
      const controller=new AbortController();
      request=controller;
      setStatus("loading");
      void loadGround({lon:here.lng,lat:here.lat},820,version,AbortSignal.any([controller.signal,AbortSignal.timeout(10000)]))
        .catch(()=>null).then(result=>{
          if (disposed || controller.signal.aborted) return;
          grid=result;
          if (grid) attach();
          else {clear();setStatus("unavailable");}
        });
    };
    const failed=(event:{sourceId?:string;error:{message:string}})=>{
      if (event.sourceId!==id || disposed) return;
      grid=null;
      clear();
      setStatus("unavailable");
    };
    const styleChanged=()=>{
      if (grid && !map.getTerrain()) {
        roofs.current?.setTerrain(null);
        setStatus("loading");
      }
    };
    const first=requestAnimationFrame(update);
    map.on("moveend",update);
    map.on("style.load",styleChanged);
    map.on("idle",attach);
    map.on("error",failed);
    return ()=>{
      disposed=true;
      cancelAnimationFrame(first);
      request?.abort();
      map.off("moveend",update);
      map.off("style.load",styleChanged);
      map.off("idle",attach);
      map.off("error",failed);
      clear();
    };
  },[map,roofs,version,attempt]);

  useEffect(()=>{
    const section=site?.profiles[0];
    if (!map || !section) return;
    const markers=section.ends.map((point,i)=>{
      const element=document.createElement("div");
      element.className="ground-marker";
      element.textContent=(i ? "B " : "A ")+(i ? section.samples.at(-1)! : section.samples[0]).toFixed(1)+" m";
      return new Marker({element,anchor:i?"bottom":"top"}).setLngLat(point).addTo(map);
    });
    const update=()=>markers.forEach(marker=>{marker.getElement().hidden=map.getZoom()<17;});
    update();
    map.on("zoomend",update);
    return ()=>{
      map.off("zoomend",update);
      markers.forEach(marker=>marker.remove());
    };
  },[map,site]);
  return { status:version ? status : undefined, retry:()=>setAttempt(n=>n+1) };
}
