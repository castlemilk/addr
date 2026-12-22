import { useState } from "react";
import { requestEvidence, useEvidence } from "../evidence-client";
export { EvidenceRequestError, requestEvidence, useEvidence } from "../evidence-client";
import { propertyOperation, propertyPath } from "../property-links";
import type { FeatureCollection, Polygon } from "geojson";
import { recordKey } from "../design/layers";
import { designLink } from "../explorer/street";
import { pointQuery } from "../history/types";
import { historyLink } from "../history/links";
import type { PropertyData } from "../explorer/types";
import type { Terrain } from "./export";
import { selectionFilters, sitePin, type Assessment, type SiteQuery, type SiteResults } from "./types";
import { useSearchParams } from "next/navigation";
import { facetIndex, facetKey, roofStudy, studyLink, sunAssessment, type RoofModel } from "./roof";
import { changeQuery } from "../explorer/display";

// Search parameters arrive as strings. Reuse the generated HTTP types so
// replaying the same selection through MCP preserves numbers, including zero.
const numericFields=new Set(propertyOperation("sites").parameters
  .filter(({schema})=>schema.type==="number" || schema.type==="integer").map(p=>p.name));

export function siteFilters(params:Pick<URLSearchParams,"get">,fields:readonly (keyof SiteQuery)[]):SiteQuery {
  return Object.fromEntries(fields.flatMap(key=>{
    const raw=params.get(key);
    return raw ? [[key,numericFields.has(key) ? Number(raw) : raw]] : [];
  }));
}

export function photoLink(address:{id:number;uuid?:string},query:SiteQuery) {
  const selection=selectionFilters(query);
  return historyLink(address)+(selection.size ? "&"+selection : "");
}

export function drainageLink(address:{id:number;uuid?:string},query:SiteQuery) {
  const params=selectionFilters(query);
  params.set("tool","water");
  return designLink(address)+"&"+params;
}

export function hydroLink(address:{id:number;uuid?:string},query:SiteQuery) {
  const params=selectionFilters(query);
  params.set("tool","hydro");
  if (query.hydroVersion) params.set("hydroVersion",query.hydroVersion);
  return designLink(address)+"&"+params;
}

export function serviceLink(address:{id:number;uuid?:string},query:SiteQuery,layer:string,sourceId:string) {
  const params=selectionFilters(query);
  params.set("tool","services");
  params.set("service",recordKey({layer,sourceId}));
  return designLink(address)+"&"+params;
}

export function reviewLink(id:number,review:SiteResults["photoReviews"][string]|null|undefined,query:SiteQuery,index?:number) {
  const kind=query.photoReview;
  if (!review?.addressUuid || !kind) return;
  const match=index??review.spots.findIndex(p=>kind==="flagged" || kind===p.kind);
  const spot=review.spots[match];
  if (!spot || (kind!=="flagged" && kind!==spot.kind)) return;
  const pin=pointQuery(review.version,match);
  if (!pin.photoSpot) return;
  return photoLink({id,uuid:review.addressUuid},query)+"&"+new URLSearchParams(pin);
}

export function siteUrl(query:SiteQuery) {
  const params=new URLSearchParams();
  for (const [key,value] of Object.entries(query)) {
    if (value!=null && value!=="") params.set(key,String(value));
  }
  return propertyOperation("sites").path+"?"+params;
}

export function assessmentUrl(key:string,snapshot?:string,heatVersion?:string) {
  const params=new URLSearchParams();
  if (snapshot) params.set("snapshot",snapshot);
  if (heatVersion) params.set("heatVersion",heatVersion);
  return propertyPath("assessment",key)+(params.size ? "?"+params : "");
}

export type LayerPage={
  uuid:string;
  layer:string;
  layerVersion:string;
  page:{limit:number;offset:number;total:number;nextOffset:number|null};
  street?:{surfaces:{key:string}[]};
};
type LayerCollection=LayerPage & FeatureCollection;
const queryFields:{name:string;schema:{type:string;pattern?:string;maximum?:number}}[]=propertyOperation("layer").parameters;
const versionPattern=new RegExp(queryFields.find(p=>p.name==="layerVersion")!.schema.pattern!);
export const layerLimit=queryFields.find(p=>p.name==="limit")!.schema.maximum!;
const changed="The layer changed. Retry to refresh it.";

/** All app layer URLs use the canonical UUID, including district addresses. */
export async function readLayerPage<T extends LayerCollection=LayerCollection>(url:string,signal:AbortSignal) {
  const {pathname,searchParams}=new URL(url,"http://localhost");
  const result=await requestEvidence<T>(url,signal);
  const {uuid,layer,layerVersion,page,features}=result;
  const offset=Number(searchParams.get("offset"));
  const version=searchParams.get("layerVersion");
  if (result.type!=="FeatureCollection" || !uuid || !layer || pathname!==propertyPath("layer",uuid,layer) ||
      !versionPattern.test(layerVersion) || (version!==null && layerVersion!==version) ||
      !page || page.offset!==offset || !Number.isSafeInteger(page.total) || page.total<offset ||
      !Number.isSafeInteger(page.limit) || page.limit<1 || page.limit>layerLimit ||
      !Array.isArray(features) || features.length!==Math.min(page.limit,page.total-offset) ||
      page.nextOffset!==(offset+features.length<page.total ? offset+features.length : null) ||
      features.some(f=>f?.type!=="Feature" || f.properties?.addressUuid!==uuid)) throw Error(changed);
  if (layer==="street") {
    const keys=new Set(features.map(f=>f.properties?.key));
    if (!Array.isArray(result.street?.surfaces) || result.street.surfaces.some(s=>!keys.has(s.key))) throw Error(changed);
  }
  return result;
}

// Pin every later page to the first. Street grids belong to their individual
// features, so page one's metadata alone would silently drop later grids.
export async function completeLayer<T extends LayerCollection=LayerCollection>(
  url:string,signal:AbortSignal,version?:(response:T)=>string|undefined,
) {
  const first=await readLayerPage<T>(url,signal);
  if (first.page.offset!==0) throw Error("The layer is incomplete. Retry to refresh it.");
  const {pathname,searchParams}=new URL(url,"http://localhost");
  searchParams.set("layerVersion",first.layerVersion);
  let offset=first.page.nextOffset;
  while (offset!=null) {
    searchParams.set("offset",String(offset));
    const next=await readLayerPage<T>(pathname+"?"+searchParams,signal);
    if (next.page.total!==first.page.total || version?.(next)!==version?.(first)) throw Error(changed);
    first.features.push(...next.features);
    if (next.street) first.street?.surfaces.push(...next.street.surfaces);
    offset=next.page.nextOffset;
  }
  if (first.features.length!==first.page.total) throw Error("The layer is incomplete. Retry to refresh it.");
  return {...first,page:{...first.page,limit:first.features.length,nextOffset:null}};
}

export async function sitePolygons(url:string,signal:AbortSignal) {
  return (await completeLayer<FeatureCollection<Polygon> & LayerPage>(url,signal)).features;
}

const initiallyHidden=["candidate","roof"];
export function useSiteLayers(assessment:Assessment|undefined,tab:string) {
  const address=assessment && selectedAddress(assessment);
  const uuid=address?.chosen.uuid;
  const [masks,setMasks]=useState<{key:string;hidden:string[]}>();
  const key=uuid+"-"+tab;
  const hidden=masks?.key===key ? masks.hidden : initiallyHidden;
  const show=(layer:string)=>!hidden.includes(layer);
  const toggle=(layer:string)=>setMasks({key,hidden:show(layer) ? [...hidden,layer] : hidden.filter(k=>k!==layer)});
  const street=tab==="street";
  const fetchLayer=street && show("trees") || tab==="flood" && show("roof");
  const extra=useEvidence<Awaited<ReturnType<typeof sitePolygons>>>(uuid && fetchLayer ?
    propertyPath("layer",uuid,street ? "trees" : "roofs")+"?limit=100" : undefined,sitePolygons);
  const terrain=useEvidence<Terrain>(uuid && tab==="terrain" ? propertyPath("terrain",uuid)+"?scope=lot" : undefined);
  const overlays=extra.data?.filter(f=>f.geometry.type==="Polygon" && f.properties?.kind===(street ? "tree" : "primary"));
  return {tab,site:assessment?.site,record:address?.record,hidden,show,toggle,extra,overlays,terrain};
}

export type SiteLayers=ReturnType<typeof useSiteLayers>;

export function selectedAddress({site,uuid}:Assessment) {
  const record=sitePin(site,uuid)??site.addresses[0];
  return {record,chosen:record.local??record};
}

export function roofUrl(uuid:string,sun:boolean,record?:string|null) {
  const rain=record==null ? "rainMm=1" : new URLSearchParams({rainRecord:record}).toString();
  return propertyPath("model",uuid)+"?"+rain+(sun ? "&includeSun=true" : "");
}

export function useRoofPlan(uuid?:string) {
  // Manual amounts scale the one-millimetre catchment locally. A recorded
  // amount must be resolved by the model service, including for a dry day.
  const query=useSearchParams();
  const study=roofStudy(query);
  const record=study.sun ? null : query.get("rainRecord");
  const path=uuid && roofUrl(uuid,study.sun,record);
  const result=useEvidence<RoofModel>(path);
  const sunlight=study.sun ? sunAssessment(result.data,study) : undefined;
  const [visible,show]=useState(true);
  const index=facetIndex(uuid,query.get("roofFacet"));
  const active=result.data?.catchment?.facets[index] ? index : 0;
  const pick=(i:number)=>changeQuery({roofFacet:facetKey(uuid,i)},true);
  const link=studyLink(study,facetKey(uuid,active))+(record==null ? "" : "&"+new URLSearchParams({rainRecord:record}));
  return {...result,path,record,study,sunlight,active,pick,link,visible,show};
}

export type RoofPlan=ReturnType<typeof useRoofPlan>;

export function siteAddress(data:PropertyData) {
  return data.address.suburb?.toUpperCase()==="MOOROOLBARK" && data.items.some(i=>i.kind==="lot") ? data.address.uuid : undefined;
}

export function useAssessment(key?:string,snapshot?:string,heatVersion?:string) {
  return useEvidence<Assessment>(key ? assessmentUrl(key,snapshot,heatVersion) : undefined);
}

export function useSites(query?:SiteQuery) {
  return useEvidence<SiteResults>(query ? siteUrl(query) : undefined);
}
