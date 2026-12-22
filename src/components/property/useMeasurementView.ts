import { useEffect } from "react";
import type { LineString } from "geojson";
import { LngLat, LngLatBounds, type Map as PropertyMap } from "maplibre-gl";
import type { Centre, Transect } from "@/lib/elevation";
import { DETAIL_ZOOM } from "@/lib/map-estimates/types";
import type { SitePinCheck } from "@/lib/pin-check";
import type { ContextRecord } from "@/lib/surroundings";
import { propertyZoom } from "./useNeighbourhood";

// Pin, street and water measurements can arrive in any order. Frame the
// endpoints in one place so even a failed optional query leaves a usable
// view of the other measurements and the slope.
export function useMeasurementView(map:PropertyMap|null,pin:Centre|null|undefined,check:SitePinCheck|undefined,
  record:ContextRecord|undefined,water:LineString|undefined,profile?:Transect,study?:readonly [number,number,number,number]) {
  const [west,south,east,north]=study ?? [];
  const edge=check?.nearestEdge;
  const peer=check?.vicmapAlternative?.address;
  useEffect(()=>{
    const ground=west!=null && south!=null && east!=null && north!=null;
    if(!map || !pin || (!edge && !record && !water && !ground))return;
    const bounds=new LngLatBounds().extend([pin.lon,pin.lat]);
    const point=record?.nearestPoint;
    if(point)bounds.extend([point.lon,point.lat]);
    if(edge)bounds.extend([edge.lon,edge.lat]);
    if(peer)bounds.extend([peer.lon,peer.lat]);
    if(water)for(const [lon,lat] of water.coordinates)bounds.extend([lon,lat]);
    // Changing only the selected point or water input keeps the camera.
    if(ground)bounds.extend([west,south]).extend([east,north]);
    const profileBounds=profile && new LngLatBounds().extend(bounds).extend(profile.ends[0]).extend(profile.ends[1]);
    const bearing=map.getBearing();
    const frame=()=>{
      const {clientWidth:w,clientHeight:h}=map.getCanvas();
      const options={bearing,padding:Math.min(125,w*.16,h*.16),maxZoom:propertyZoom(map.getContainer())};
      if(profileBounds){
        const combined=map.cameraForBounds(profileBounds,options);
        // A long transect must not switch off the detailed 3D scene.
        if(combined?.zoom!=null && combined.zoom>=DETAIL_ZOOM)return combined;
      }
      if(ground) {
        const fit=map.cameraForBounds(bounds,options);
        if(fit?.zoom!=null && fit.zoom<DETAIL_ZOOM && !record && !water && !edge) {
          const close=map.cameraForBounds(bounds,{bearing,padding:6,maxZoom:DETAIL_ZOOM});
          if(close?.zoom!=null && close.zoom>=DETAIL_ZOOM)return close;
        }
        return fit;
      }
      return map.cameraForBounds(bounds,record || water ? options : {
        bearing,padding:Math.min(176,Math.min(w,h)*.26),maxZoom:20,
      });
    };
    let target=frame();
    if(!target)return;
    map.easeTo({...target,duration:350});
    let fitting=map.isMoving();
    const settled=()=>{fitting=false;};
    const resize=()=>{
      // The phone panel can change the canvas height during an ease. Refit
      // from the actual coordinates, unless the user has moved the camera.
      if(!fitting && (!target?.center || target.zoom==null ||
          map.getCenter().distanceTo(LngLat.convert(target.center))>.2 ||
          Math.abs(map.getZoom()-target.zoom)>.01 || Math.abs(map.getBearing()-bearing)>.01))return;
      target=frame();
      if(target)map.jumpTo(target);
    };
    map.on("moveend",settled);
    map.on("resize",resize);
    return ()=>{
      map.off("moveend",settled);
      map.off("resize",resize);
    };
  },[map,pin,profile,record,water,peer,edge,west,south,east,north]);
}
