import { locationPath,type Suburb } from "./types";

// Written out so a suburb page doesn't carry the whole property catalogue. scripts/test-public-pages.mjs checks them against it.
const reads="/api/v1/suburbs";
export const paths={suburbs:reads,suburbProfile:reads+"/{sal}",suburbBoundary:reads+"/{sal}/boundary",suburbProperties:reads+"/{sal}/properties",compareSuburbs:"/api/v1/compare/suburbs"};

export type Params=Pick<URLSearchParams,"get">;
export type Patch=Record<string,string|number|boolean|null|undefined>;

export const searchKeys=["q","state","postcode","measure","coverage","min","max","sort","bbox"] as const;
export const overviewKeys=[...searchKeys,"offset","map","pick","compare"] as const;
export const propertyKeys=["q","street","pin","parcel","mapped","bbox"] as const;
export const profileKeys=[...propertyKeys,"offset","map","selected","from","compare"] as const;

export function subset(source:Params,keys:readonly string[]) {
  const result=new URLSearchParams();
  for (const key of keys) {
    const v=source.get(key);
    if (v && v.length<2400) result.set(key,v);
  }
  return result;
}
export function amend(params:URLSearchParams,patch:Patch) {
  for (const [key,v] of Object.entries(patch)) {
    if (v==null || v==="" || v===false) params.delete(key);
    else params.set(key,String(v));
  }
  return params;
}
export function withQuery(path:string,params:URLSearchParams) {
  return path+(params.size ? "?"+params : "");
}
export function suburbPath(s:Pick<Suburb,"state"|"slug">,from:string,compare?:string) {
  return withQuery(locationPath(s),amend(new URLSearchParams(),{from,compare}));
}

// Reconstruct a fixed path using a whitelist. Never follow a caller-supplied URL.
export function returnToSearch(from:string|null) {
  return withQuery("/suburbs",subset(new URLSearchParams(from??""),overviewKeys));
}
export function returnToSuburb(s:Pick<Suburb,"state"|"slug">,uuid:string,origin:string|null) {
  const q=subset(new URLSearchParams(origin??""),profileKeys);
  q.set("selected",uuid);
  return withQuery(locationPath(s),q)+"#properties";
}
export function suburbUrl(operation:"suburbProfile"|"suburbProperties"|"suburbBoundary",sal:string,params=new URLSearchParams()) {
  return withQuery(paths[operation].replace("{sal}",encodeURIComponent(sal)),params);
}
export function searchUrl(params:URLSearchParams) {
  return withQuery(paths.suburbs,params);
}
/** Suburbs spelt almost like a search, and councils with that name. */
export const nearUrl=(term:string)=>"/api/suburbs/map?"+new URLSearchParams({near:term});
export function compareUrl(codes:string[],version?:string) {
  return withQuery(paths.compareSuburbs,amend(new URLSearchParams(),{codes:codes.join(","),version}));
}
