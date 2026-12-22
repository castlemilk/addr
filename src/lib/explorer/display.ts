import { clearGround } from "../ground/view";
import { localMercator } from "../local-mercator";
import { byAddress, type AreaRow, type Item, type Layer, type Metric, type PropertyData } from "./types";
import { activeProfile, ELEVATION_CREDIT, ELEVATION_SOURCE, type Transect } from "../elevation";
import { explorerLink } from "./street";
import { scenarioLink } from "../scenarios/types";

export function addressParts(text: string) {
  const [street,...place]=text.replace(/ MOOROOLBARK 3138$/,", Mooroolbark VIC 3138").split(",");
  return { street:nice(street).replace(/\d[a-z]\b/g,s=>s.toUpperCase()), place:place.join(",").trim() };
}

export function nice(text: string) {
  return text.replace(/^Unit\s+UNIT\s+/i,"Unit ").toLowerCase().replace(/(^|[\s\-/])([a-z])/g, (_, sep, letter) => sep+letter.toUpperCase());
}

export function waterName(text:string) {
  return nice(text).replace(/\(\w|\b(?:[a-z]\.){2,}/gi,s=>s.toUpperCase()).replace(/\bR\/B\b|\bRb\b/g,"R/B");
}

export function format(value: number | undefined | null, unit = "", digits = unit ? 1 : 0) {
  if (value == null || !Number.isFinite(value)) return "—";
  if (unit==="%" && digits>0) {
    const limit=10**-digits;
    if (value>0 && value<limit) return "<"+limit+"%";
    if (value<100 && value>100-limit) return ">"+(100-limit)+"%";
  }
  return value.toLocaleString("en-AU", { maximumFractionDigits:digits }) + (unit ? (unit === "%" || unit === "°" ? "" : " ") + unit : "");
}

export function mapLink({ address }: {address:Pick<PropertyData["address"],"id"|"uuid"|"lat"|"lon">}, studio = false, street = false, elevation = false) {
  const query = new URLSearchParams({ address:String(address.id), addressUuid:address.uuid,
    lat:String(address.lat), lon:String(address.lon) });
  if (studio) query.set("studio","1");
  if (street) query.set("street","1");
  if (elevation) query.set("elevation","1");
  return "/map?"+query;
}

export function sceneLink(item: Item, addressId?: number) {
  if (!item.scene) return;
  const kind = item.group==="roofs" ? "building" : item.kind==="roof_fixture" ? "solar_panel" : item.kind;
  const query = new URLSearchParams({ scene:item.scene, kind, status:"all", layer:"model", lots:"lot" });
  if (addressId) query.set("address",String(addressId));
  if (item.object) query.set("object",item.object);
  return "/scenes?" + query;
}

export const comparisonFor: Record<Layer,Metric> = {
  elevation:"grade",street:"strip",overview:"lot",trees:"canopy",survey:"survey",objects:"solar",ground:"pool",roofs:"aerialRoof",
};

export function filterLayer(items: Item[], layer: Layer) {
  if (layer==="overview") return items;
  if (layer==="street") return [
    ...items.filter(item => item.group==="street"),
    ...items.filter(item => item.kind==="streetPoint"),
    ...items.filter(item => (item.stripShare ?? 0) >= .1 && ["trees","ground","objects"].includes(item.group)),
  ];
  return items.filter(item => item.group===layer);
}

export function defaultItem(items: Item[], layer: Layer, metric?: Metric) {
  if (metric==="solar" || metric==="pool") return items.find(i=>i.kind===(metric==="solar" ? "solar_panel" : "pool"));
  if (metric==="paths" || metric==="crossings") {
    const part = items.find(i=>i.kind===(metric==="paths" ? "path" : "crossing"));
    if (part) return part;
  }
  if (layer==="street") return items.find(i => i.kind==="strip") ?? items.find(i => i.kind==="frontage");
  if (layer==="trees") return items.find(i => i.trial?.nearby.aerial && i.reference) ?? items.find(i => i.reference) ?? items[0];
  if (layer==="overview") return items.find(i => i.kind==="lot") ?? items[0];
  return items[0];
}

export const resetFilters = { ...clearGround,groundView:null,nearby:null,siteOutline:null,surroundings:null,vicmapFeature:null,vicmapVersion:null,vicmapScope:null,vicmapPeer:null,markUfi:null,q:null,page:null,group:null,missing:null,range:null,pin:null,sort:null };

export function changeQuery(changes: Record<string,string | null>, replace = false, fragment = "") {
  const url = new URL(window.location.href);
  for (const [key,value] of Object.entries(changes)) {
    if (value===null || value==="") url.searchParams.delete(key);
    else url.searchParams.set(key,value);
  }
  const href = url.pathname + url.search + fragment;
  if (href !== window.location.pathname + window.location.search + window.location.hash) {
    if (replace) window.history.replaceState(null,"",href);
    else window.history.pushState(null,"",href);
  }
}

export function download(source: string | Blob, name: string, type: string) {
  const a = document.createElement("a");
  const url = URL.createObjectURL(source instanceof Blob ? source : new Blob([source],{type}));
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}

export function csv(rows: (string | number | null | undefined)[][]) {
  return rows.map(row => row.map(value => {
    if (typeof value === "number") return String(value);
    const text = String(value ?? "");
    const safe = /^[\s]*[=+@-]/.test(text) ? "'" + text : text;
    return '"' + safe.replaceAll('"','""') + '"';
  }).join(",")).join("\r\n") + "\r\n";
}

export const credit = "addr estimates and mapped data. Vicmap © State of Victoria (DTP), CC BY 4.0. Retain source terms.";

export function itemCsv(data: PropertyData, items: Item[]) {
  const rows = items.map(i => [data.address.uuid,data.address.full_address,i.key,i.group,i.label,i.source,i.area,i.width,i.length,
    i.height,i.reference?.height,i.trial?.one.aerial,i.trial?.nearby.aerial,i.lotShare,i.stripShare,i.scene,i.object,i.notes,
    i.facts?.map(f => f.name+" "+f.value+(f.unit ?? "")).join(" | "),i.reference?.ufi,credit]);
  return csv([["Address UUID","Address","Item","Layer","Feature","Source","Plan m²","Width m","Length m","Height m",
    "Historical match m","Photo trial m","Neighbourhood trial m","Share on lot","Share on strip","Scene","Object","Notes","Details","Survey match","Attribution"],...rows]);
}

export function profileCsv(data:PropertyData, section:Transect) {
  const [a,b]=section.ends;
  const rows=section.samples.map((z,i)=>{
    const t=i/(section.samples.length-1);
    const coordinate=(axis:0|1)=>Number((a[axis]+(b[axis]-a[axis])*t).toFixed(9));
    return [data.address.uuid,data.address.full_address,section.street,Number((section.length*t).toFixed(2)),
      coordinate(0),coordinate(1),z,data.elevation?.version,"Estimated from 1970s–80s mapping",ELEVATION_CREDIT,ELEVATION_SOURCE];
  });
  return csv([["Address UUID","Address","Street origin","Distance from A m","Longitude","Latitude","Ground m AHD",
    "Release","Method","Attribution","Source"],...rows]);
}

export function saveItems(data: PropertyData, items: Item[]) {
  download(itemCsv(data,items),"addr-"+data.address.id+".csv","text/csv;charset=utf-8");
}

export function closed(ring:number[][], index:number) {
  const points=[...ring];
  const a=points[0], b=points[points.length-1];
  if (a[0]!==b[0] || a[1]!==b[1]) points.push(a);
  // RFC 7946 winding. Translate to the first point for small geographic polygons.
  const winding=points.slice(1).reduce((sum,p,i)=>sum+(points[i][0]-a[0])*(p[1]-a[1])-(p[0]-a[0])*(points[i][1]-a[1]),0);
  if (index===0 ? winding<0 : winding>0) points.reverse();
  return points;
}

export function featureCollection(data: PropertyData, items: Item[]) {
  const { uuid } = data.address;
  const frame = localMercator(data.address);
  const features = items.map(({ rings, shape, ...properties }) => {
    delete properties.segments;
    const coords = rings.map(r => r.map(([x,y]) => frame.unproject(x,y)));
    const geometry = shape==="point" ? {type:"Point", coordinates:coords[0][0]} :
      shape==="line" ? {type:"LineString",coordinates:coords[0]} :
      {type:"Polygon",coordinates:coords.map(closed)};
    // GeoJSON Z would mean ellipsoidal height. Keep AHD samples explicitly labelled.
    const section=properties.kind==="profile" ? activeProfile(data.elevation,properties.key) : undefined;
    return {type:"Feature",geometry,properties:{ addressUuid:uuid,...properties,
      ...(section ? {groundMetresAhd:section.samples, sampleIntervalMetres:section.length/(section.samples.length-1),
        elevationSource:ELEVATION_SOURCE, elevationRelease:data.elevation?.version} : {}) }};
  });
  return { type:"FeatureCollection", features, attribution:credit };
}

export function saveGeometry(data: PropertyData, items: Item[]) {
  download(JSON.stringify(featureCollection(data,items)),
    "addr-"+data.address.id+".geojson","application/geo+json");
}

export function metricLayer(metric: Metric): Layer {
  if (metric==="planningOverlap") return "overview";
  if (["lot","buildings","built","savedRoof","aerialRoof"].includes(metric)) return metric==="lot" ? "overview" : "roofs";
  if (metric==="elevation" || metric==="grade" || metric==="relief") return "elevation";
  if (metric==="crowns" || metric==="canopy") return "trees";
  if (metric==="survey") return "survey";
  if (metric==="solar") return "objects";
  if (metric==="pool") return "ground";
  return "street";
}

export function comparisonLink(row: AreaRow, metric: Metric) {
  if (metric==="planningOverlap") return scenarioLink(row,"flood");
  const cover = metric==="green" || metric==="dark";
  return explorerLink(row,metricLayer(metric))+"&metric="+metric+(cover ? "&cover=1" : "");
}

export function uniqueSites<T extends AreaRow>(rows: T[], metric: Metric) {
  const seen = new Set<number>();
  return rows.filter(r => {
    if (r.value===null) return false;
    if (r.surface===null || byAddress(metric)) return true;
    if (seen.has(r.surface)) return false;
    seen.add(r.surface);
    return true;
  });
}
