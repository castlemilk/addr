import type { FeatureCollection } from "geojson";
import { format, waterName } from "../explorer/display";
import { designLink } from "../explorer/street";
import type { WaterAsset, WaterContext } from "./types";
import catalogue from "./vicmap-hydro.json";

export const hydroColours=Object.fromEntries(Object.entries(catalogue.groups).map(([key,{colour}])=>[key,colour]));
export const waterDistance=(m:number)=>m===0 ? "0 m" : m<.1 ? "<0.1 m" : format(m,"m",2);
export const waterLabel=(row:WaterAsset)=>row.layer==="mw_waterway_structures" ? row.name : waterName(row.name);

// Preserve a user's map toggles independently of the district search filter.
// A misspelt group must never silently open all the layers.
export function hydroGroups(names:string[],param?:string|null) {
  if (param==null || param==="all") return names;
  if (param==="none") return [];
  const keys=param.split(",");
  return keys.every(k=>names.includes(k)) ? names.filter(k=>keys.includes(k)) : undefined;
}

export type HydroView={
  version:string;
  water:WaterContext;
  layers:string[];
  distance:number;
  selected?:WaterAsset;
};

export function hydroParams({version,layers,distance,selected}:HydroView) {
  return new URLSearchParams({hydroVersion:version,hydroLayers:layers.join(",")||"none",maxHydroDistanceM:String(distance),
    ...(selected?.vicmap ? {hydroUfi:String(selected.vicmap.ufi)} : {})});
}

export function inspectHydro(address:{id:number;uuid?:string},view:HydroView,asset?:WaterAsset) {
  const query=hydroParams(view);
  query.set("tool","hydro");
  if (asset?.vicmap) query.set("hydroUfi",String(asset.vicmap.ufi));
  return designLink(address)+"&"+query;
}

export function visibleWater({water,layers,distance}:HydroView) {
  return water.nearby.filter(r=>r.distanceM<=distance && layers.includes(r.layer));
}

// Use the clipped GIS shapes without putting source metadata, private service
// records or flood-study geometry into a MapLibre worker.
export function hydroGeometry(view?:HydroView):FeatureCollection {
  const rows=view ? visibleWater(view) : [];
  const selected=view?.selected?.sourceId;
  return {type:"FeatureCollection",features:rows.flatMap(({paths,layer,sourceId})=>paths.map(geometry=>({
    type:"Feature" as const,geometry,properties:{sourceId,group:layer,colour:hydroColours[layer],selected:selected===sourceId},
  })))};
}
