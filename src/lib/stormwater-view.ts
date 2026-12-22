import type { Feature, FeatureCollection, Point, LineString } from "geojson";
import type { CityDrains, DrainRecord } from "./stormwater";
import type { LayerPage } from "./sites/client";
import { searchScale } from "./geodesy";

export type DrainFeature=Feature<Point|LineString,{addressUuid:string;stormwater:DrainRecord}>;
export type DrainMap=FeatureCollection<DrainFeature["geometry"],DrainFeature["properties"]> & LayerPage & {
  stormwater:CityDrains;layer:"stormwater";attribution:string;
};
export type DrainMode="both"|"pits"|"pipes";
export type DrainSelection={mode:DrainMode;key?:string;version?:string;view?:"fit"|"record"};
export const recordOf=(f:DrainFeature)=>f.properties.stormwater;
export const drainKind=(a:DrainRecord)=>a.layer==="stormwater-pits" ? "pits" : "pipes";
export const labelOf=(a:DrainRecord)=>a.reference==null ? "Pipe, row "+a.sourceRow :
  (drainKind(a)==="pits" ? "Pit " : "Pipe ")+a.reference;
export const gapLabel=(gap:number)=>gap>=1000 ? (gap/1000).toFixed(2)+" km" : gap<.01 ? "<0.01 m" : gap.toFixed(2)+" m";
export const drainColours={pits:"#ffc843",pipes:"#3542b1",selected:"#cc3e0c",rim:"#17364e"};

export function drainSelection(params:URLSearchParams,restore:boolean):DrainSelection|undefined{
  const mode=params.get("stormwater");
  if(mode!=="pits" && mode!=="pipes" && mode!=="both")return;
  const key=restore ? params.get("drain") : null;
  if(!key)return {mode,view:"fit"};
  return {mode,key,view:"record",version:params.get("drainVersion") || undefined};
}

export function filterDrains(features:DrainFeature[],mode:DrainMode) {
  return mode==="both" ? features : features.filter(f=>drainKind(recordOf(f))===mode);
}

export function matchesDrains(map:DrainMap,uuid:string,summary:CityDrains) {
  if(map.uuid!==uuid || map.layer!=="stormwater" || map.stormwater?.version!==summary.version ||
    map.stormwater.radiusM!==summary.radiusM || map.stormwater.pits!==summary.pits || map.stormwater.pipes!==summary.pipes ||
    map.features.length!==summary.pits+summary.pipes)return false;
  const keys=new Set<string>();
  let pits=0;
  for(const f of map.features) {
    const a=f.properties?.stormwater;
    if(!a || typeof a.key!=="string" || !a.key || (a.layer!=="stormwater-pits" && a.layer!=="drainpipes") ||
      keys.has(a.key) || f.properties.addressUuid!==uuid ||
      (drainKind(a)==="pits" ? f.geometry?.type!=="Point" : f.geometry?.type!=="LineString"))return false;
    if(f.geometry.type==="Point")pits++;
    keys.add(a.key);
  }
  return pits===summary.pits;
}

// Only the catalogue features are exported. No circle, selection or
// proximity measurement is ever drawn as part of the drainage network.
export function drainExport(map:DrainMap,mode:DrainMode) {
  const features=filterDrains(map.features,mode);
  return {type:map.type,uuid:map.uuid,layer:map.layer,selection:mode,stormwater:map.stormwater,
    attribution:map.attribution,features};
}

export function drainShapes(pin:{lon:number;lat:number},radius:number,visible:DrainFeature[],selected?:DrainRecord) {
  const {lon,lat}=pin;
  const {metresLon,metresLat}=searchScale([lon,lat,lon,lat]);
  const ring=Array.from({length:97},(_,i)=>{
    const a=i%96*Math.PI/48;
    return [lon+radius*Math.cos(a)/metresLon,lat+radius*Math.sin(a)/metresLat];
  });
  const features:Feature<Point|LineString>[]=[{type:"Feature",geometry:{type:"LineString",coordinates:ring},
    properties:{kind:"search"}}];
  for(const f of visible) {
    const a=recordOf(f);
    features.push({type:"Feature",geometry:f.geometry,properties:{key:a.key,kind:drainKind(a),selected:a===selected}});
  }
  if(selected){
    features.push({type:"Feature",properties:{kind:"target"},geometry:{type:"Point",coordinates:[selected.nearestLon,selected.nearestLat]}});
    features.push({type:"Feature",properties:{kind:"gap"},geometry:{type:"LineString",
      coordinates:[[lon,lat],[selected.nearestLon,selected.nearestLat]]}});
  }
  return {type:"FeatureCollection" as const,features};
}
