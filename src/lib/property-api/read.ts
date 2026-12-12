import { addressSuggestions } from "../address-catalogue";
import { addressByKey } from "../address-details";
import { ELEVATION_CREDIT,ELEVATION_NOTE,ELEVATION_SOURCE,foundation } from "../elevation";
import { credit,featureCollection,mapLink,uniqueSites } from "../explorer/display";
import { explorerLink,RESERVE_SOURCE,ROAD_SOURCE } from "../explorer/street";
import { VICMAP_TREES } from "../map-estimates/types";
import { areaSnapshot } from "../explorer/index-read";
import { propertyContext,registerContext,type PropertyContext } from "../explorer/property";
import { matchesOverlap,METRICS,type AreaRow,type Item,type Metric,type Overlap } from "../explorer/types";
import { roofSolid } from "../roof-solid";
import { groundField } from "../scenarios/grid";
import { groundAt,study } from "../scenarios/study";
import { SCENARIOS, type Planning } from "../scenarios/types";
import { catalog,layers,metricInfo,openapi,request,RequestFault,root,settings,unavailable,type ApiLayer } from "./contract";

type Query=ReturnType<typeof request>["values"];
const href=(uuid:string)=>root+"/properties/"+encodeURIComponent(uuid);
const origin=({lon,lat}:{lon:number;lat:number})=>({lon,lat});

function paginate<T>(rows:T[],values:Query) {
  const limit=Number(values.limit),offset=Number(values.offset);
  const total=rows.length;
  return {items:rows.slice(offset,offset+limit),page:{limit,offset,total,nextOffset:offset+limit<total ? offset+limit : null}};
}

function search(values:Query) {
  const near=values.lat!=null ? {lat:Number(values.lat),lon:Number(values.lon)} : undefined;
  const results=addressSuggestions(String(values.q),near).slice(0,Number(values.limit))
    .flatMap(({id,uuid,title,lat,lon,distance_meters,ambiguous,suggestion,sharedBoundary,preview})=>uuid ? [{
      id,uuid,name:title,lat,lon,distanceMetres:distance_meters,ambiguous:!!ambiguous,suggestion:!!suggestion,
      sharedBoundary:!!sharedBoundary,property:href(uuid),explore:explorerLink({id,uuid}),
      preview:preview && {areaM2:preview.plotArea,gradePercent:preview.grade,stripWidthM:preview.stripWidth,crowns:preview.trees},
    }] : []);
  return {results};
}

async function compare(values:Query) {
  const metric=values.metric as Metric;
  const result=await areaSnapshot(metric,String(values.suburb).toUpperCase());
  if (!result) throw new RequestFault(404,"unknown_suburb","No such locality in this register.");
  const measured=result.rows.filter((row):row is AreaRow & {value:number}=>row.value!=null && Number.isFinite(row.value));
  const direction=values.order==="asc" ? 1 : -1;
  const candidates=values.group==="site" ? uniqueSites(measured,metric) : measured;
  const rows=candidates.filter(({value})=>(values.min==null || value>=Number(values.min)) &&
    (values.max==null || value<=Number(values.max)) &&
    (values.overlap==null || matchesOverlap(value,values.overlap as Overlap))).sort((a,b)=>direction*(a.value-b.value) || a.id-b.id);
  const {items,page}=paginate(rows,values);
  return {...metricInfo(metric),suburb:result.suburb,order:values.order,group:values.group,page,measured:measured.length,
    missing:result.rows.length-measured.length,attribution:credit,
    results:items.map(({id,uuid,name,lat,lon,value})=>({id,uuid,name,lat,lon,value,property:href(uuid)}))};
}

function summary(planning:Planning|null) {
  if (!planning) return null;
  const {credit,version,percent,areaM2,sources,controls}=planning;
  return {version,credit,sources,areaM2,percent,codes:[...new Set(controls.map(c=>c.code))],
    note:"Clipped planning controls. No overlap does not rule out flooding. Check current official mapping."};
}

function property({data,planning:plan}:PropertyContext) {
  const {address,other,status,titles,canopy,elevation,metrics,warnings,sources,saved,pinCount,district,items}=data;
  const {uuid,id,full_address:name,suburb,state,postcode}=address;
  const api=href(uuid);
  const selected=items.find(i=>i.kind==="primary");
  const counts=Object.keys(layers).map(key=>{
    const count=key==="planning" ? plan?.controls.length ?? null : items.filter(item=>item.group===key).length;
    return [key,{count,href:api+"/layers/"+key}];
  });
  return {
    address:{id,uuid,name,suburb,state,postcode,...origin(address)},pinCount,otherAtPin:other.slice(0,25),
    status:status ?? null,titles,district,metrics:Object.fromEntries(Object.keys(METRICS).map(k=>[k,metrics[k as Metric] ?? null])),
    roof:selected ? {source:selected.source,areaM2:selected.area,heightM:selected.height ?? null,facts:selected.facts,notes:selected.notes} : null,
    elevation:elevation ? {version:elevation.version,lowAhd:elevation.low,highAhd:elevation.high,meanAhd:elevation.mean,
      downhillBearing:elevation.bearing,gradePercent:elevation.grade,profiles:elevation.profiles,source:ELEVATION_SOURCE,
      credit:ELEVATION_CREDIT,note:ELEVATION_NOTE} : null,
    planning:summary(plan),
    canopy:canopy ? {centres:canopy.centres,crowns:canopy.crowns,coverage:canopy.coverage,fullScans:canopy.fullScans,
      minCrowns:canopy.minCrowns,maxCrowns:canopy.maxCrowns} : null,
    frontages:data.street.map(({name,roadId,length,reading,strip})=>({name,roadId,lengthM:length,reading,
      strip:strip ? {areaM2:strip.area,widthM:strip.width,remainingM2:strip.remaining,pathM2:strip.pathArea,
        crossingM2:strip.crossingArea,visibleGreenM2:strip.green,darkM2:strip.dark,support:strip.support} : null})),
    saved,attribution:credit,sources,warnings,layers:Object.fromEntries(counts),
    links:{self:api,explore:explorerLink(address),map:mapLink(data),model:selected ? api+"/model" : null,
      terrain:elevation ? api+"/terrain" : null,
      scenarios:Object.fromEntries(SCENARIOS.map(m=>[m,api+"/scenarios/"+m]))},
  };
}

/** Whitelist public feature fields. Local scene IDs, review records and internal trials stay local. */
function feature(item:Item,index:number):Item {
  const {group,kind,label,source,rings,shape,area,height,length,width,radius,lotShare,stripShare,
    centred,reference,notes,facts}=item;
  const key=kind==="primary" || group==="elevation" ? item.key : group+"-"+index;
  return {key,group,kind,label,source,rings,shape,area,height,length,width,radius,lotShare,stripShare,centred,reference,notes,facts};
}

function layerData({data,planning}:PropertyContext,layer:ApiLayer,values:Query) {
  const {uuid}=data.address;
  if (layer==="planning") {
    if (!planning) unavailable("Both planning layers and a covered lot are required.");
    const {page,items}=paginate(planning.controls,values);
    return {uuid,layer,type:"FeatureCollection",page,attribution:planning.credit,planning:summary(planning),
      features:items.map(({geometry,...properties})=>({type:"Feature",geometry,properties:{addressUuid:uuid,...properties}}))};
  }
  const {items,page}=paginate(data.items.filter(i=>i.group===layer),values);
  if (!page.total && (layer==="elevation" || layer==="lot")) unavailable("No "+layers[layer].toLowerCase()+" for this address.");
  const collection=featureCollection(data,items.map((item,i)=>feature(item,page.offset+i)));
  const streetKeys=new Map(items.map((item,i)=>[item.key,collection.features[i].properties.key]));
  const street=layer==="street" ? {
    roadSource:ROAD_SOURCE,reserveSource:RESERVE_SOURCE,
    surfaceNote:"Vicmap Basemaps aerial estimates. Rows run from the lot edge towards the street, columns along the frontage. Green and dark are row-major digits from 0 to 9, indicating approximate cell coverage in ninths.",
    surfaces:data.street.flatMap(({name,roadId,front,reserveIds,strip},i)=>{
      const key=streetKeys.get("side-"+i);
      return strip?.grid && key ? [{key,name,roadId,reserveIds,front,roadEdge:strip.roadEdge,...strip.grid}] : [];
    }),
  } : undefined;
  return {uuid,layer,page,...collection,sources:data.sources,warnings:data.warnings,street,
    surveySource:layer==="survey" ? VICMAP_TREES : undefined,
    note:"Whole features can extend beyond the lot. Lengths and heights in metres, areas in m², shares from 0 to 1. Missing detections cannot establish absence."};
}

function terrain({data}:PropertyContext) {
  const {address,elevation,items}=data;
  const lots=items.filter(i=>i.group==="lot");
  if (!elevation || lots.length!==1) unavailable("No single lot with mapped elevation.");
  const centre=origin(address);
  const ground=groundAt(centre,elevation.version);
  const field=ground && groundField(centre,lots[0].rings,ground);
  if (!field) unavailable("The terrain grid is incomplete or outside coverage.");
  const values=field.indices.map(i=>i<0 ? null : Number(field.ground[i].toFixed(2)));
  return {uuid:address.uuid,version:elevation.version,source:ELEVATION_SOURCE,credit:ELEVATION_CREDIT,notes:ELEVATION_NOTE,
    grid:{...field.frame,unit:"m AHD",values}};
}

function model({data:{address,items,elevation},selected}:PropertyContext) {
  const item=items.find(i=>i.kind==="primary");
  if (!selected || !item) unavailable("No selected roof at this address.");
  const solid=roofSolid(selected.building);
  if (!solid) unavailable("The selected outline has no closed surface. Read the roofs layer instead.");
  const ground=groundAt(address,elevation?.version);
  const pad=ground && foundation(ground,item.rings[0],selected.building.eaveHeight);
  const {plan,surface,volume,pitch,peak}=solid.measurements;
  return {uuid:address.uuid,origin:origin(selected.building.centroid),source:selected.source,notes:item.notes,
    axes:["east","north","up"],unit:"m",baseAhd:pad?.base ?? null,terrain:pad ? elevation?.version : null,
    points:solid.points,groups:solid.groups,indices:"Zero-based triangles. Heights are relative to the common building base.",
    registered:solid.registered,profile:item.height==null ? "illustrative" : "estimated",
    measurements:{planM2:plan,surfaceM2:surface,volumeM3:volume,pitchDegrees:pitch,peakM:peak}};
}

export async function readPropertyApi(path:string[],params:URLSearchParams,signal:AbortSignal) {
  const {name,id,values,layer}=request(path,params);
  if (name==="catalog") return catalog;
  if (name==="openapi") return openapi();
  if (name==="search") return search(values);
  if (name==="compare") return compare(values);
  const result=addressByKey(/^\d+$/.test(id) ? Number(id) : id.toLowerCase());
  if ("error" in result) throw new RequestFault(result.status,"address_not_found",result.error);
  const fast=name==="terrain" || name==="flood" || (name==="layer" && ["street","planning","elevation","lot"].includes(layer));
  const context=fast ? registerContext(result.address,result.district) : await propertyContext(result.address,signal,result.district);
  switch (name) {
    case "property": return property(context);
    case "layer": return layerData(context,layer,values);
    case "terrain": return terrain(context);
    case "model": return model(context);
    default: return study(context,settings(name,values),values.series===true);
  }
}
