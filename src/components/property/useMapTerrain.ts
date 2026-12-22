import { useEffect, useState, type RefObject } from "react";
import type { Map as PropertyMap, LngLat } from "maplibre-gl";
import { groundLabels } from "./groundLabels";
import { ELEVATION_CREDIT, ELEVATION_SOURCE, ELEVATION_ZOOM, loadGround,
  type GroundGrid, type SiteElevation } from "@/lib/elevation";
import type { RealRoofLayer } from "@/lib/real-roof-layer";

type State = "loading" | "ready" | "unavailable" | "zoom";
const minZoom=16;

/** Keep the raster base and the custom mesh in one elevation release. Only the
 * camera window changes on a pan. Selection and the lot profile stay put. */
export function useMapTerrain(map:PropertyMap | null, roofs:RefObject<RealRoofLayer | null>,
  site:SiteElevation | undefined, threeD:boolean, showProfile=true) {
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
      if (!map.getSource(id)) return;
      if (map.getTerrain()?.source===id) map.setTerrain(null);
      // Discard pending tiles as well. A source left over from another
      // centre can report loaded before the new ground is drawable.
      map.removeSource(id);
    };
    const attach=()=>{
      if (disposed || applying || !grid || map.isMoving()) return;
      if (!map.getSource(id) && !map.getStyle()) return;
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
        // An initial camera flight can finish after the first DEM tile. In
        // that order the map reports a real height under a camera still
        // aimed at sea level. Reconcile only the resting, ground-clamped
        // view. Never interrupt a gesture or change a manual elevation.
        if (!map.isSourceLoaded(id)) return;
        if (map.getCenterClampedToGround()) {
          const ground=map.queryTerrainElevation(map.getCenter());
          if (ground!=null && Number.isFinite(ground) && Math.abs(map.getCenterElevation()-ground)>.01) {
            map.setCenterElevation(ground);
          }
        }
        roofs.current?.setTerrain(grid);
        setStatus("ready");
      } finally { applying=false; }
    };
    // An unrelated street or imagery tile can keep the map from reaching
    // idle. Let MapLibre commit the DEM tile before sampling its elevation.
    const afterRender=()=>{
      map.off("render",attach);
      map.once("render",attach);
    };
    const sourceChanged=(event:{sourceId:string;isSourceLoaded:boolean})=>{
      if(event.sourceId===id && event.isSourceLoaded)afterRender();
    };
    const update=()=>{
      // With a UUID-only link the map can start a kilometre away from
      // the address. Load the resting window once, never a mid-flight one.
      if (disposed || applying || map.isMoving()) return;
      const here=map.getCenter();
      if (map.getZoom()<minZoom) {
        request?.abort();
        previous=null; grid=null; clear();setStatus("zoom");
        return;
      }
      if (previous && here.distanceTo(previous)<120) {
        if (grid) afterRender();
        return;
      }
      request?.abort();
      // The DEM tiles belong to the whole release. On a long pan, replace
      // just the local model grid. Detaching the terrain here discards tiles
      // already drawn at the destination and can reset the camera to sea level.
      if (previous && here.distanceTo(previous)>320) {
        grid=null;
        roofs.current?.setTerrain(null);
      }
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
        attach();
      }
    };
    const first=requestAnimationFrame(update);
    map.on("moveend",update);
    map.on("style.load",styleChanged);
    map.on("sourcedata",sourceChanged);
    map.on("idle",attach);
    map.on("error",failed);
    return ()=>{
      disposed=true;
      cancelAnimationFrame(first);
      request?.abort();
      map.off("moveend",update);
      map.off("style.load",styleChanged);
      map.off("sourcedata",sourceChanged);
      map.off("render",attach);
      map.off("idle",attach);
      map.off("error",failed);
      clear();
    };
  },[map,roofs,version,attempt]);

  useEffect(()=>{
    const section=site?.profiles[0];
    if (!map || !section || !showProfile) return;
    return groundLabels(map,section);
  },[map,site,showProfile]);
  return { status:version ? status : undefined, retry:()=>setAttempt(n=>n+1) };
}
