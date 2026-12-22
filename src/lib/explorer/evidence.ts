import { createHash } from "node:crypto";
import { addressSuggestions } from "../address-catalogue";
import { addressByKey } from "../address-details";
import { ELEVATION_CREDIT,ELEVATION_NOTE,ELEVATION_SOURCE,foundation } from "../elevation";
import { credit,featureCollection,mapLink,uniqueSites } from "./display";
import { explorerLink,RESERVE_SOURCE,ROAD_SOURCE } from "./street";
import { VICMAP_TREES } from "../map-estimates/types";
import { areaSnapshot,districtOrigin } from "./index-read";
import { projectPolygons } from "../studio-site";
import { propertyContext,registerContext,type PropertyContext } from "./property";
import { matchesOverlap,METRICS,type AreaRow,type Item,type Metric,type Overlap } from "./types";
import { hasSharedRoof } from "../property-roof";
import { roofCatchment,roofFacets,roofSolid } from "../roof-solid";
import { groundField,lotTerrain } from "../scenarios/grid";
import { groundAt,roofExposure,study } from "../scenarios/study";
import { SCENARIOS, type Planning } from "../scenarios/types";
import type { PlainMessage } from "@bufbuild/protobuf";
import type {
  ComparePropertiesRequest, ExploreFloodRequest, ExploreHeatRequest, ExploreWindRequest,
  GetPropertyRequest, GetPropertyLayerRequest, GetPropertyModelRequest, GetPropertyTerrainRequest,
  SearchPropertiesRequest,
} from "../../gen/property/v1/property_pb";
import catalog from "../../gen/property/v1/catalog.json";
import { serviceAreasAt } from "../service-areas";
import { stormwaterAt } from "../stormwater";
import { surroundingsAt } from "../surroundings";
import { layers,propertyPath,type ApiLayer } from "../property-links";
import { EvidenceError } from "./evidence-error";
import { readHistory } from "../history/read";
import { readStationWind } from "../scenarios/wind-reader";
import type { WindQuery } from "../scenarios/station-wind";
import { readRainfall, resolveRainRecord } from "../design/rain-reader";
import { rainSource, type RainQuery } from "../design/rainfall";
import { propertyIdentity } from "../records/links";
import { changeRoof, effectiveContext, recordAddress } from "../records/effective";
import { sourceReadings } from "../records/fields";
import { withRoofHeight } from "../records/application";
import { measurementAreas, measurementSites, type MeasurementSitesQuery } from "../records/measurement-sites";
import { qualityReport, type QualityQuery } from "../records/quality";
import { readPropertyRecord } from "../records/read";
import type { RecordQuery } from "../records/types";
import { readGroundSection } from "../ground/read";
import type { GroundQuery } from "../ground/types";
import { siteDesign } from "../design/read";
import type { DesignQuery } from "../design/types";
import { querySites, siteAssessment } from "../sites/read";
import type { GetSiteAssessmentRequest, QuerySitesRequest } from "../../gen/property/v1/sites_pb";

import type * as Suburbs from "../../gen/property/v1/suburbs_pb";
import { boundary,compareSuburbs,profile,searchSuburbs } from "../suburbs/search";
import { listProperties } from "../suburbs/addresses";
import { valuation } from "../suburbs/valuation";

export { EvidenceError };

// The Go handler has validated the request and filled defaults before dispatch.
type Query =
  | {operation:"suburbs"; request:PlainMessage<Suburbs.SearchSuburbsRequest>}
  | {operation:"suburbProfile"; request:PlainMessage<Suburbs.GetSuburbProfileRequest>}
  | {operation:"suburbBoundary"; request:PlainMessage<Suburbs.GetSuburbBoundaryRequest>}
  | {operation:"suburbProperties"; request:PlainMessage<Suburbs.ListSuburbPropertiesRequest>}
  | {operation:"compareSuburbs"; request:PlainMessage<Suburbs.CompareSuburbsRequest>}
  | {operation:"comparables"; request:PlainMessage<Suburbs.GetPropertyComparablesRequest>}
  | {operation:"valuation"; request:PlainMessage<Suburbs.GetPropertyValuationRequest>}
  | {operation:"search"; request:PlainMessage<SearchPropertiesRequest>}
  | {operation:"sites"; request:PlainMessage<QuerySitesRequest>}
  | {operation:"stationWind"; request:WindQuery}
  | {operation:"rainfall"; request:RainQuery}
  | {operation:"design"; request:DesignQuery}
  | {operation:"assessment"; request:PlainMessage<GetSiteAssessmentRequest>}
  | {operation:"compare"; request:PlainMessage<ComparePropertiesRequest>}
  | {operation:"measurementAreas"; request:Record<string,never>}
  | {operation:"measurementSites"; request:MeasurementSitesQuery}
  | {operation:"propertyQuality"; request:QualityQuery}
  | {operation:"propertyRecord"; request:RecordQuery}
  | {operation:"property"; request:PlainMessage<GetPropertyRequest>}
  | {operation:"layer"; request:PlainMessage<GetPropertyLayerRequest>}
  | {operation:"model"; request:PlainMessage<GetPropertyModelRequest>}
  | {operation:"groundSection"; request:GroundQuery}
  | {operation:"terrain"; request:PlainMessage<GetPropertyTerrainRequest>}
  | {operation:"flood"; request:PlainMessage<ExploreFloodRequest>}
  | {operation:"heat"; request:PlainMessage<ExploreHeatRequest>}
  | {operation:"wind"; request:PlainMessage<ExploreWindRequest>};

function unavailable(message:string):never { throw new EvidenceError(422,message); }
const href=(uuid:string)=>propertyPath("property",uuid);
const origin=({lon,lat}:{lon:number;lat:number})=>({lon,lat});

function paginate<T>(rows:T[],values:Pick<GetPropertyLayerRequest,"limit"|"offset">) {
  const limit=Number(values.limit),offset=Number(values.offset);
  const total=rows.length;
  return {items:rows.slice(offset,offset+limit),page:{limit,offset,total,nextOffset:offset+limit<total ? offset+limit : null}};
}

function search(values:PlainMessage<SearchPropertiesRequest>) {
  const near=values.lat!=null ? {lat:Number(values.lat),lon:Number(values.lon)} : undefined;
  const results=addressSuggestions(String(values.q),near).slice(0,Number(values.limit))
    .flatMap(({id,uuid,title,lat,lon,distance_meters,ambiguous,suggestion,sharedBoundary,preview})=>uuid ? [{
      id,uuid,name:title,lat,lon,distanceMetres:distance_meters,ambiguous:!!ambiguous,suggestion:!!suggestion,
      sharedBoundary:!!sharedBoundary,property:href(uuid),explore:explorerLink({id,uuid}),
      preview:preview && {pinCheck:preview.pinCheck,areaM2:preview.plotArea,gradePercent:preview.grade,stripWidthM:preview.stripWidth,crowns:preview.trees},
    }] : []);
  return {results};
}

async function compare(values:PlainMessage<ComparePropertiesRequest>) {
  const metric=values.metric as Metric;
  const result=await areaSnapshot(metric,String(values.suburb).toUpperCase());
  if (!result) throw new EvidenceError(404,"No such locality in this register.");
  const measured=result.rows.filter((row):row is AreaRow & {value:number}=>row.value!=null && Number.isFinite(row.value));
  const direction=values.order==="asc" ? 1 : -1;
  const candidates=values.group==="site" ? uniqueSites(measured,metric) : measured;
  const rows=candidates.filter(({value})=>(values.min==null || value>=Number(values.min)) &&
    (values.max==null || value<=Number(values.max)) &&
    (values.overlap==null || matchesOverlap(value,values.overlap as Overlap))).sort((a,b)=>direction*(a.value-b.value) || a.id-b.id);
  const {items,page}=paginate(rows,values);
  return {...catalog.metrics.find(m=>m.metric===metric),suburb:result.suburb,order:values.order,group:values.group,page,measured:measured.length,
    missing:result.rows.length-measured.length,attribution:credit,
    results:items.map(({id,uuid,name,lat,lon,value})=>({id,uuid,name,lat,lon,value,property:href(uuid)}))};
}

function summary(planning:Planning|null) {
  if (!planning) return null;
  const {credit,version,percent,areaM2,sources,controls}=planning;
  return {version,credit,sources,areaM2,percent,codes:[...new Set(controls.map(c=>c.code))],
    note:"Clipped planning controls. No overlap does not rule out flooding. Check current official mapping."};
}

function property({data,planning:plan,surfaceKey}:PropertyContext) {
  const {address,other,status,titles,canopy,elevation,metrics,warnings,sources,saved,pinCount,district,items}=data;
  const {uuid,id,full_address:name,suburb,state,postcode}=address;
  const api=href(uuid);
  const hasSite=surfaceKey && suburb?.toUpperCase()==="MOOROOLBARK";
  const selected=items.find(i=>i.kind==="primary");
  const counts=Object.keys(layers).map(key=>{
    const count=key==="planning" ? plan?.controls.length ?? null :
      key==="providers" ? data.serviceAreas?.areas.length ?? null :
      key==="surroundings" ? data.surroundings ? data.surroundings.parcels+data.surroundings.lines+data.surroundings.casements : null :
      key==="stormwater" ? data.stormwater ? data.stormwater.pits+data.stormwater.pipes : null :
      items.filter(item=>item.group===key).length;
    return [key,{count,href:propertyPath("layer",uuid,key)}];
  });
  return {
    address:{id,uuid,name,suburb,state,postcode,...origin(address)},pinCount,otherAtPin:other.slice(0,25),
    identity:propertyIdentity(address,surfaceKey,status),applied:data.applied,status:status ?? null,titles,district,metrics:Object.fromEntries(Object.keys(METRICS).map(k=>[k,metrics[k as Metric] ?? null])),
    roof:selected ? {source:selected.source,areaM2:selected.area,heightM:selected.height ?? null,facts:selected.facts,notes:selected.notes} : null,
    elevation:elevation ? {version:elevation.version,lowAhd:elevation.low,highAhd:elevation.high,meanAhd:elevation.mean,
      downhillBearing:elevation.bearing,gradePercent:elevation.grade,profiles:elevation.profiles,source:ELEVATION_SOURCE,
      credit:ELEVATION_CREDIT,note:ELEVATION_NOTE} : null,
    surveyMarks:data.surveyMarks,serviceAreas:data.serviceAreas,stormwater:data.stormwater,
    surroundings:data.surroundings,pinCheck:data.pinCheck,
    planning:summary(plan),
    canopy:canopy ? {centres:canopy.centres,crowns:canopy.crowns,coverage:canopy.coverage,fullScans:canopy.fullScans,
      minCrowns:canopy.minCrowns,maxCrowns:canopy.maxCrowns} : null,
    frontages:data.street.map(({name,roadId,length,reading,strip})=>({name,roadId,lengthM:length,reading,
      strip:strip ? {areaM2:strip.area,widthM:strip.width,remainingM2:strip.remaining,pathM2:strip.pathArea,
        crossingM2:strip.crossingArea,visibleGreenM2:strip.green,darkM2:strip.dark,support:strip.support} : null})),
    saved,attribution:credit,sources,warnings,layers:Object.fromEntries(counts),
    links:{self:api,record:propertyPath("propertyRecord",uuid),explore:explorerLink(address),map:mapLink(data),model:selected ? propertyPath("model",uuid) : null,
      terrain:elevation ? propertyPath("terrain",uuid) : null,
      groundSection:elevation ? propertyPath("groundSection",uuid) : undefined,
      lotTerrain:elevation ? propertyPath("terrain",uuid)+"?scope=lot" : undefined,
      design:hasSite ? propertyPath("design",uuid) : undefined,
      assessment:hasSite ? propertyPath("assessment",uuid) : undefined,
      stationWind:hasSite ? propertyPath("stationWind",uuid) : undefined,
      rainfall:hasSite ? propertyPath("rainfall",uuid) : undefined,
      scenarios:Object.fromEntries(SCENARIOS.map(m=>[m,propertyPath(m,uuid)]))},
  };
}

/** Whitelist public feature fields. Local scene IDs, review records and internal trials stay local. */
function feature(item:Item,index:number):Item {
  const {group,kind,label,source,rings,shape,area,height,length,width,radius,lotShare,stripShare,
    centred,reference,notes,facts}=item;
  const key=kind==="primary" || group==="elevation" ? item.key : group+"-"+index;
  return {key,group,kind,label,source,rings,shape,area,height,length,width,radius,lotShare,stripShare,centred,reference,notes,facts};
}

// Hash the public, ordered collection before slicing. A corrected shape, a new
// warning or a different address must invalidate a cursor even at the same count.
function pageLayer<M extends {uuid:string},F>(metadata:M,features:F[],values:PlainMessage<GetPropertyLayerRequest>) {
  const layer=values.layer;
  const layerVersion=createHash("sha256").update(JSON.stringify([layer,metadata,features])).digest("hex").slice(0,24);
  if (values.layerVersion && values.layerVersion!==layerVersion) {
    unavailable("This property layer changed. Discard earlier pages and restart at the first page.");
  }
  const {page,items}=paginate(features,values);
  return {type:"FeatureCollection",layer,layerVersion,...metadata,features:items,page};
}

function layerData({data,planning}:PropertyContext,layer:ApiLayer,values:PlainMessage<GetPropertyLayerRequest>) {
  const {uuid}=data.address;
  if (layer==="planning") {
    if (!planning) unavailable("Both planning layers and a covered lot are required.");
    return pageLayer({uuid,attribution:planning.credit,planning:summary(planning)},
      planning.controls.map(({geometry,...properties})=>({type:"Feature",geometry,properties:{addressUuid:uuid,...properties}})),values);
  }
  const items=data.items.filter(i=>i.group===layer);
  if (!items.length && (layer==="elevation" || layer==="lot")) unavailable("No "+layers[layer].toLowerCase()+" for this address.");
  const collection=featureCollection(data,items.map(feature));
  const streetKeys=new Map(items.map((item,i)=>[item.key,collection.features[i].properties.key]));
  const street=layer==="street" ? {
    roadSource:ROAD_SOURCE,reserveSource:RESERVE_SOURCE,
    surfaceNote:"Vicmap Basemaps aerial estimates. Rows run from the lot edge towards the street, columns along the frontage. Green and dark are row-major digits from 0 to 9, indicating approximate cell coverage in ninths.",
    surfaces:data.street.flatMap(({name,roadId,front,reserveIds,strip},i)=>{
      const key=streetKeys.get("side-"+i);
      return strip?.grid && key ? [{key,name,roadId,reserveIds,front,roadEdge:strip.roadEdge,...strip.grid}] : [];
    }),
  } : undefined;
  const result=pageLayer({uuid,attribution:collection.attribution,sources:data.sources,warnings:data.warnings,street,
    surveySource:layer==="survey" ? VICMAP_TREES : undefined,
    note:"Whole features can extend beyond the lot. Lengths and heights in metres, areas in m², shares from 0 to 1. Missing detections cannot establish absence."},collection.features,values);
  if (street) {
    const visible=new Set(result.features.map(f=>f.properties.key));
    result.street={...street,surfaces:street.surfaces.filter(s=>visible.has(s.key))};
  }
  return result;
}

async function terrain({data,surfaceKey,lotGeometry}:PropertyContext,scope="buffered") {
  const {address,elevation,items}=data;
  const lots=items.filter(i=>i.group==="lot");
  if (!elevation || lots.length!==1) unavailable("No single lot with mapped elevation.");
  const centre=origin(address);
  const ground=groundAt(centre,elevation.version);
  // A secondary address may be outside the sampled grid even though the
  // representative has complete lot coverage. Only the buffered read requires it.
  const field=ground && groundField(centre,lots[0].rings,ground);
  const pin=scope==="lot" && surfaceKey && lotGeometry ? await districtOrigin(surfaceKey) : undefined;
  const shape=pin && lotGeometry ? projectPolygons(lotGeometry,pin.lon,pin.lat)[0] : lots[0].rings;
  const sampler=pin && (pin.lon!==centre.lon || pin.lat!==centre.lat) ? groundAt(pin,elevation.version) : ground;
  const grid=scope==="lot" ? sampler && shape && lotTerrain(pin??centre,shape,sampler) : field && {
    ...field.frame,values:field.indices.map(i=>i<0 ? null : Number(field.ground[i].toFixed(2))),
  };
  if (!grid) unavailable("The terrain grid is incomplete or outside coverage.");
  return {uuid:address.uuid,scope,buffered:!!field,version:elevation.version,source:ELEVATION_SOURCE,
    credit:ELEVATION_CREDIT,notes:ELEVATION_NOTE+(pin ? " Grid aligned to the district site representative." : ""),
    grid:{...grid,unit:"m AHD"}};
}

async function model(context:PropertyContext,request:PlainMessage<GetPropertyModelRequest>,raw:PropertyContext) {
  const {includeSun,rainRecord,trialHeightM}=request;
  const height=sourceReadings(recordAddress(raw),raw).find(row=>row.key==="roof.height");
  if (trialHeightM!=null) {
    const trial=raw.selected && height?.original!=null && withRoofHeight(raw.selected,trialHeightM,Number(height.original));
    if (!trial || !raw.selected) unavailable("This peak needs a closed source roof with every eave above the base.");
    context=changeRoof(raw,{...trial,source:raw.selected.source+" · height preview"},true);
  }
  const {data:{address,items,elevation},selected} = context;
  const item=items.find(i=>i.kind==="primary");
  if (!selected || !item) unavailable("No selected roof at this address.");
  const solid=roofSolid(selected.building);
  if (!solid) unavailable("The selected outline has no closed surface. Read the roofs layer instead.");
  const ground=groundAt(address,elevation?.version);
  const pad=ground && foundation(ground,item.rings[0],selected.building.eaveHeight);
  const {plan,surface,volume,pitch,peak}=solid.measurements;
  const observed=rainRecord ? await resolveRainRecord(await siteAssessment(context),rainRecord) : undefined;
  const rainMm=observed?.rainMm??request.rainMm;
  const facets=rainMm!=null || includeSun ? roofFacets(solid) : undefined;
  return {uuid:address.uuid,trialHeightM,eaveHeightM:selected.building.eaveHeight,sourceVersion:height?.version,
    applied:context.data.applied?.find(value=>value.effect==="roof"),origin:origin(selected.building.centroid),
    source:selected.source,notes:[item.notes,...context.data.warnings.filter(text=>/Fieldwork|correction/.test(text))].join(" "),
    axes:["east","north","up"],unit:"m",baseAhd:pad?.base ?? null,terrain:pad ? elevation?.version : null,
    points:solid.points,groups:solid.groups,indices:"Zero-based triangles. Heights are relative to the common building base.",
    registered:solid.registered,sharedRoof:hasSharedRoof(selected),profile:item.height==null ? "illustrative" : "estimated",
    catchment:rainMm!=null ? {...roofCatchment(solid,rainMm,facets),recorded:observed && rainSource(observed)} : undefined,
    sunlight:includeSun && facets ? roofExposure(context,solid,facets) : undefined,
    measurements:{planM2:plan,surfaceM2:surface,volumeM3:volume,pitchDegrees:pitch,peakM:peak}};
}

export async function readEvidence({operation,request}:Query,signal:AbortSignal) {
  if (operation==="suburbs") return searchSuburbs(request);
  if (operation==="suburbProfile") return profile(request);
  if (operation==="suburbBoundary") return boundary(request);
  if (operation==="suburbProperties") return listProperties(request);
  if (operation==="compareSuburbs") return compareSuburbs(request);
  if (operation==="measurementAreas") return measurementAreas(signal);
  if (operation==="measurementSites") return measurementSites(request,signal);
  if (operation==="propertyQuality") return qualityReport(request,signal);
  if (operation==="search") return search(request);
  if (operation==="sites") return querySites(request,signal);
  if (operation==="compare") return compare(request);
  const id=request.key;
  const result=addressByKey(/^\d+$/.test(id) ? Number(id) : id.toLowerCase());
  if ("error" in result) throw new EvidenceError(result.status,result.error);
  if (operation==="comparables" || operation==="valuation") {
    const value=valuation(result.address.uuid,request.version);
    return operation==="comparables" ? value.evidence : value;
  }
  if (operation==="groundSection") return readGroundSection(result.address,!!result.district,request);
  if (operation==="layer" && request.layer==="surroundings") {
    const match=await surroundingsAt(result.address);
    if(!match)unavailable("No verified Vicmap parcel and road context for this address pin.");
    const {summary,rows}=match;
    return pageLayer({uuid:result.address.uuid,attribution:summary.attribution,surroundings:summary},
      rows.map(({record,geometry})=>({type:"Feature",geometry,properties:{addressUuid:result.address.uuid,surrounding:record}})),request);
  }
  if (operation==="layer" && request.layer==="stormwater") {
    const match=await stormwaterAt(result.address);
    if(!match) unavailable("No checked City of Melbourne drainage records for this pin.");
    const {summary,rows}=match;
    return pageLayer({uuid:result.address.uuid,attribution:summary.attribution,stormwater:summary},
      rows.map(({asset,geometry})=>({type:"Feature",geometry,properties:{addressUuid:result.address.uuid,stormwater:asset}})),request);
  }
  if (operation==="layer" && request.layer==="providers") {
    const match=await serviceAreasAt(result.address);
    if (!match) unavailable("No verified service area coverage for this pin.");
    const {summary,rows}=match;
    return pageLayer({uuid:result.address.uuid,attribution:summary.attribution,serviceAreas:summary},
      rows.map(({area,geometry})=>({type:"Feature",geometry,properties:{addressUuid:result.address.uuid,serviceArea:area}})),request);
  }
  const fast=operation==="stationWind" || operation==="rainfall" || operation==="terrain" || operation==="flood" || operation==="design" || operation==="assessment" ||
    (operation==="layer" && ["street","planning","elevation","lot"].includes(request.layer));
  const raw=fast ? registerContext(result.address,result.district) : await propertyContext(result.address,signal,result.district);
  const context=fast || operation==="propertyRecord" || (operation==="model" && (request.original || request.trialHeightM!=null))
    ? raw : await effectiveContext(raw,signal);
  switch (operation) {
    case "stationWind": return readStationWind(await siteAssessment(context),request);
    case "rainfall": return readRainfall(await siteAssessment(context),request);
    case "design": return siteDesign(context,request,signal);
    case "assessment": return siteAssessment(context,request.snapshot,request.heatVersion);
    case "propertyRecord": return readPropertyRecord(context,!!result.district,request,signal);
    case "property": {
      const value=property(context);
      if (!request.includeHistory) return value;
      const {history}=await readHistory(context.data,signal);
      return {...value,history};
    }
    case "layer": return layerData(context,request.layer as ApiLayer,request);
    case "terrain": return terrain(context,request.scope);
    case "model": return model(context,request,raw);
    case "flood": return study(context,{scenario:operation,rise:Number(request.rise)},request.series);
    case "wind": return study(context,{scenario:operation,bearing:Number(request.bearing),trees:!!request.trees,
      historicalHeights:request.historicalHeights,planting:request.planting},request.series);
    case "heat": return study(context,{scenario:operation,season:request.season==="winter"?"winter":"summer",
      hour:Number(request.hour),trees:!!request.trees,historicalHeights:request.historicalHeights,planting:request.planting},request.series);
  }
}
