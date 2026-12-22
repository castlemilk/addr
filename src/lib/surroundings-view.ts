import type { Feature, FeatureCollection } from "geojson";
import { pinDistance } from "./address-matches";
import type { SitePinCheck } from "./pin-check";
import type { LayerPage } from "./sites/client";
import type { ContextGeometry, ContextRecord, ContextSummary } from "./surroundings";

export type VicmapFeature=Feature<ContextGeometry,{addressUuid:string;surrounding:ContextRecord}>;
export type SurroundingsMap=FeatureCollection<ContextGeometry,VicmapFeature["properties"]> & LayerPage & {
  layer:"surroundings";surroundings:ContextSummary;attribution:string;
};

export const groups=["parcels","casements","lines"] as const;
export type VicmapGroup=typeof groups[number];
export const contextStyle={
  parcels:{name:"Parcels",layer:"parcel_view",geometry:"MultiPolygon",colour:"#177458"},
  casements:{name:"Road casements",layer:"road_casement_polygon",geometry:"Polygon",colour:"#996633"},
  lines:{name:"Roads and paths",layer:"tr_road",geometry:"LineString",colour:"#716096"},
};
export const contextColour="#9d1971";
export const contextItem=(f:VicmapFeature)=>f.properties.surrounding;
export const contextKey=(a:Pick<ContextRecord,"layer"|"ufi">)=>a.layer+"."+a.ufi;
export const groupOf=(a:ContextRecord)=>groups.find(g=>contextStyle[g].layer===a.layer);
function isNamed(name?:string):name is string {
  return !!name?.trim() && name.trim().toLowerCase()!=="unnamed";
}
export function labelFor(a:ContextRecord) {
  if(a.layer==="parcel_view")return "Parcel "+a.pfi;
  if(a.layer==="road_casement_polygon")return "Road casement "+a.pfi;
  if(!isNamed(a.name))return a.featureType ? "Unnamed "+a.featureType.replaceAll("_"," ") : "Transport line "+a.ufi;
  // A road and a separate trail may share a name, as at Palmyra Way.
  return a.featureType==="trail" && !/\btrail\b/i.test(a.name) ? a.name+" (trail)" : a.name;
}
export const recordDistance=(a:ContextRecord)=>a.relation==="inside" ? "Contains pin" :
  a.relation==="boundary" ? "On pin" : pinDistance(a.distanceM);
export const gapFor=(a:ContextRecord)=>recordDistance(a)+(a.relation==="nearby" ? " from pin" : "");

function roadKind(row:ContextRecord) {
  if(row.layer==="road_casement_polygon")return "roadCasement";
  if(row.layer!=="tr_road")return;
  if(row.featureType==="trail")return "trail";
  if(row.featureType==="road")return isNamed(row.name) ? "namedRoad" : "unnamedRoad";
}

type NearestTransport=NonNullable<ContextSummary["nearestTransport"]>;
const byDistance=(a:ContextRecord,b:ContextRecord)=>a.distanceM-b.distanceM || contextKey(a).localeCompare(contextKey(b));

// Use all matches for the API, and just the chosen layers and pin subset
// for the plan, map and GeoJSON. Never rank a single page of results.
export function contextStats(records:ContextRecord[]) {
  const nearestTransport:NearestTransport={};
  const atPin:ContextRecord[]=[];
  const counts={parcels:0,casements:0,lines:0};
  for(const row of records) {
    const group=groupOf(row);
    if(group)counts[group]++;
    if(row.relation!=="nearby")atPin.push(row);
    const kind=roadKind(row);
    if(!kind)continue;
    const current=nearestTransport[kind];
    if(!current || byDistance(row,current)<0)nearestTransport[kind]=row;
  }
  return {...counts,atPin,nearestTransport};
}

export function nearestRoadRecords(transport:NearestTransport) {
  return Object.values(transport).filter((row):row is ContextRecord=>!!row).sort(byDistance);
}

// Draw only the verified end of the selected record. Geometry can extend
// outside the search circle, and many datasets contain shared or nested lots.
export function contextMeasure(pin?:{lon:number;lat:number},item?:ContextRecord) {
  const target=item?.nearestPoint;
  if(!pin || !target || item.relation!=="nearby" || !Number.isFinite(target.lat) || !Number.isFinite(target.lon))return;
  const start:[number,number]=[pin.lon,pin.lat];
  const end:[number,number]=[target.lon,target.lat];
  const label=recordDistance(item);
  const data:FeatureCollection={type:"FeatureCollection",features:[
    {type:"Feature",geometry:{type:"LineString",coordinates:[start,end]},properties:{kind:"gap"}},
    {type:"Feature",geometry:{type:"Point",coordinates:end},properties:{kind:"target"}},
  ]};
  return {start,end,label,data};
}

export function activeGroups(value:string|null) {
  const names=value?.split(",");
  return groups.filter(g=>value==="all" || names?.includes(g));
}

export type PinScope="shared"|"localOnly"|"vicmapOnly";
// Keep invalid saved values until the user chooses a new comparison. A stale
// link must not silently display or export an unfiltered search.
export type PinFilter={scope:string;peer:string;version:string};

export function contextParams(enabled:VicmapGroup[],item?:ContextRecord|string,version?:string,filter?:PinFilter) {
  return {
    ...(enabled.length ? {surroundings:enabled.length===groups.length ? "all" : enabled.join(",")} : {}),
    ...(item && version ? {vicmapFeature:typeof item==="string" ? item : contextKey(item),vicmapVersion:version} : {}),
    ...(enabled.length && filter ? {vicmapScope:filter.scope,vicmapPeer:filter.peer,vicmapVersion:filter.version} : {}),
  };
}

export function matchesContext(map:SurroundingsMap,uuid:string,summary:ContextSummary) {
  if(map.uuid!==uuid || map.layer!=="surroundings" || map.surroundings?.version!==summary.version ||
    map.surroundings.radiusM!==summary.radiusM)return false;
  const counts={parcels:0,casements:0,lines:0};
  const keys=new Set<string>();
  const atPin=new Map(summary.atPin.map(item=>[contextKey(item),item.relation]));
  for(const f of map.features) {
    const item=f.properties?.surrounding;
    const group=item && groupOf(item);
    if(!group || f.properties.addressUuid!==uuid || f.geometry?.type!==contextStyle[group].geometry ||
      !item.ufi || keys.has(contextKey(item)) || !Number.isFinite(item.distanceM) ||
      item.distanceM<0 || item.distanceM>summary.radiusM)return false;
    keys.add(contextKey(item));
    if(item.relation!=="nearby") {
      if(atPin.get(contextKey(item))!==item.relation)return false;
      atPin.delete(contextKey(item));
    }
    counts[group]++;
  }
  return !atPin.size && groups.every(g=>counts[g]===summary[g] && map.surroundings[g]===summary[g]);
}

function partition(map:SurroundingsMap,features:VicmapFeature[],enabled:VicmapGroup[],check?:SitePinCheck) {
  if(!check || !!check.localAlternative===!!check.vicmapAlternative)return;
  const reverse=!!check.localAlternative;
  const alternative=check.localAlternative ?? check.vicmapAlternative;
  const address=alternative?.address, nearby=alternative?.nearby;
  if(!address?.uuid || address.uuid===map.uuid || !nearby ||
    nearby.version!==map.surroundings.version || nearby.radiusM!==map.surroundings.radiusM)return;
  // Validate all layers before hiding any. A partial list cannot distinguish
  // a unique feature from one missing from the comparison.
  const side=reverse ? "vicmapOnly" as const : "localOnly" as const;
  const peerSide=reverse ? "localOnly" as const : "vicmapOnly" as const;
  const keys=new Set([...nearby.shared,...nearby[side]]);
  const keyOf=(f:VicmapFeature)=>contextKey(contextItem(f));
  if(keys.size!==map.features.length || keys.size!==nearby.shared.length+nearby[side].length ||
    map.features.some(f=>!keys.has(keyOf(f))) || nearby[peerSide].some(k=>keys.has(k)))return;
  const shared=new Set(nearby.shared);
  const peerKeys=nearby[peerSide].filter(k=>enabled.some(g=>k.startsWith(contextStyle[g].layer+".")));
  return {address,side,peerSide,peerKeys,shared:features.filter(f=>shared.has(keyOf(f))),
    unique:features.filter(f=>!shared.has(keyOf(f)))};
}

export function contextView(map:SurroundingsMap,enabled:VicmapGroup[],check?:SitePinCheck,filter?:PinFilter) {
  const checked=map.features.filter(f=>enabled.some(g=>contextStyle[g].layer===contextItem(f).layer));
  const parts=partition(map,checked,enabled,check);
  let features=checked;
  if(filter) {
    const {scope,peer,version}=filter;
    if(!parts || peer!==parts.address.uuid || version!==map.surroundings.version ||
      (scope!=="shared" && scope!==parts.side))return;
    features=scope==="shared" ? parts.shared : parts.unique;
  }
  const surroundings={...map.surroundings,...contextStats(features.map(contextItem))};
  const collection={type:map.type,layer:map.layer,uuid:map.uuid,selection:enabled,attribution:map.attribution,
    ...(filter && {scope:filter.scope,comparisonUuid:filter.peer}),surroundings,features};
  return {collection,parts};
}

export function contextShapes(features:VicmapFeature[],selected?:ContextRecord):FeatureCollection {
  return {type:"FeatureCollection",features:features.map(f=>{
    const item=contextItem(f);
    return {type:"Feature",geometry:f.geometry,properties:{
      key:contextKey(item),group:groupOf(item),atPin:item.relation!=="nearby",selected:item===selected,
    }};
  })};
}

type ScreenBox={x:number;y:number;dx:number;dy:number};

// Keep names aligned to actual visible line segments. Do not bridge split
// carriageways, turns, unnamed links or gaps just to make a label fit.
export function roadLabels(features:VicmapFeature[],project:(pos:number[])=>number[],width:number,height:number,
  obstacles:number[][],street?:string|null,pin:number[]=[0,0]) {
  const labels:{name:string;x:number;y:number;angle:number}[]=[];
  const taken:ScreenBox[]=[];
  const target=street?.trim().toLowerCase();
  const segments=[];
  for(const f of features) {
    const {name,featureType}=contextItem(f);
    if(f.geometry.type!=="LineString" || !isNamed(name))continue;
    const points=f.geometry.coordinates.map(project);
    const priority=name.toLowerCase()===target ? 2 : featureType==="road" ? 1 : 0;
    const half=name.length*3.3+6;
    for(let i=1;i<points.length;i++) {
      const [a,b]=points[i-1], [x,y]=points[i];
      const length=Math.hypot(x-a,y-b);
      if(length<2*half)continue;
      const sign=x<a ? -1 : 1;
      const u=sign*(x-a)/length,v=sign*(y-b)/length;
      segments.push({name,priority,half,a,b,u,v,length,sign});
    }
  }
  for(const {name,half,a,b,u,v,length,sign} of segments.sort((a,b)=>b.priority-a.priority || b.length-a.length)) {
    if(labels.some(l=>l.name===name))continue;
    const dx=half*Math.abs(u)+10*Math.abs(v),dy=half*Math.abs(v)+10*Math.abs(u);
    // Prefer a placement near the visible middle, offset to one side of
    // the stroke. Try the other side before dropping a crowded name.
    const mid=Math.max(half,Math.min(length-half,-sign*(a*u+b*v)));
    for(const step of [0,-.6,.6,-1.2,1.2,-2,2]) {
      const t=Math.max(half,Math.min(length-half,mid+half*step));
      for(const offset of [-11,11]) {
        const x=a+sign*t*u-offset*v, y=b+sign*t*v+offset*u;
        if(Math.abs(x)+dx>width/2-9 || Math.abs(y)+dy>height/2-52 ||
          taken.some(r=>Math.abs(x-r.x)<dx+r.dx+8 && Math.abs(y-r.y)<dy+r.dy+8))continue;
        const covers=([px,py]:number[],padding:number)=>Math.abs((px-x)*u+(py-y)*v)<half+padding &&
          Math.abs((px-x)*v-(py-y)*u)<9+padding;
        if(covers(pin,17) || obstacles.some(p=>covers(p,8)))continue;
        labels.push({name,x,y,angle:Math.atan2(v,u)*180/Math.PI});
        taken.push({x,y,dx,dy});
        break;
      }
      if(labels.at(-1)?.name===name)break;
    }
    if(labels.length>=(width<400 ? 3 : 6))break;
  }
  return labels;
}
