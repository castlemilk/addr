import type { Feature, FeatureCollection } from "geojson";
import type { PropertyMapping } from "../property-register";

type Line = [number, number][];
export type Strip = {
  grid?: { columns:number; rows:number; green:string; dark:string };
  width: number;
  support: number;
  area: number;
  path: [number, number] | null;
  pathArea: number;
  crossings: [number, number][];
  crossingArea: number;
  remaining: number;
  green: number;
  dark: number;
  outline: Line;
  roadEdge: Line;
  pathOutline: Line | null;
  crossingOutlines: Line[];
};

export type Frontage = {
  name: string;
  roadId: number;
  reserveIds: string[];
  length: number;
  front: Line;
  trail: Line | null;
  strip: Strip | null;
  reading: "estimated" | "unavailable" | "unresolved";
};

export const ROAD_SOURCE = "https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line";
export const RESERVE_SOURCE = "https://discover.data.vic.gov.au/dataset/vicmap-property-road-casement-polygon";
export const LICENCE = "https://creativecommons.org/licenses/by/4.0/";
export const DISTRICT = "MOOROOLBARK-VICMAP";
export const SAMPLE_ADDRESS = { id:29790, uuid:"32db808e-1bd3-454c-a020-8512ee05b6e5" };

/** District PFIs and local row IDs are separate namespaces, including on the map. */
export function isDistrictAddress(uuid?: string) {
  return uuid?.startsWith("vicmap-addr-") === true;
}

export function districtIdentity(id:number) {
  return { id,uuid:"vicmap-addr-"+id };
}

export function designLink(address: { id:number; uuid?:string }) {
  return explorerLink(address)+"&view=design";
}

export function sitesLink(key?:string,tab?:string) {
  const p=new URLSearchParams({view:"sites"});
  if (key) { p.set("site",key); p.set("focus","site"); }
  if (tab) p.set("detail",tab);
  return "/explore?"+p;
}

export function explorerLink(address: { id: number; uuid?: string }, layer?: string, item?:string) {
  const query = new URLSearchParams({ address: String(address.id) });
  if (address.uuid) query.set("addressUuid", address.uuid);
  if (layer) query.set("layer", layer);
  if (item) query.set("item",item);
  return "/explore?" + query;
}

/** Only the viewing map uses these extra features. They are never parcel, roof or edit inputs. */
export function displayOutlines(mapping: PropertyMapping | null | undefined, uuid?: string): FeatureCollection | undefined {
  if (!mapping?.street?.length && !mapping?.elevation) return mapping?.outlines;
  const street: Feature[] = [];
  mapping.street?.forEach(({ front, strip, length, name }, i) => {
    const side = "side-"+i;
    const feature = (part: string, coordinates: Line, polygon: boolean, colour: string, key=side) => {
      street.push({
        type: "Feature",
        geometry: polygon ? { type: "Polygon", coordinates: [coordinates] } : { type: "LineString", coordinates },
        properties: { role: "nature_strip", id:key, part, colour, name, length, uuid, width: strip?.width },
      });
    };
    feature("Frontage", strip?.outline ?? front, !!strip, "#009b88");
    if (strip?.pathOutline) feature("Possible footpath", strip.pathOutline, true, "#6758bd",side+"-path");
    strip?.crossingOutlines.forEach((outline, j) => feature("Possible crossing " + (j + 1), outline, true, "#bb5825",side+"-crossing-"+j));
  });
  const elevation=mapping.elevation;
  if (elevation) {
    const add=(coordinates:Line, id:string, part:string, colour:string)=>{
      street.push({type:"Feature",geometry:{type:"LineString",coordinates},
        properties:{role:"elevation",id,part,colour}});
    };
    for (const {z,lines} of elevation.contours) {
      lines.forEach((line,i)=>add(line,"contour-"+z+"-"+i,z+" m AHD contour","#087a91"));
    }
    const section=elevation.profiles[0];
    if (section) add(section.ends,"profile-0","Ground profile","#bb4517");
  }
  return { type: "FeatureCollection", features: [...mapping.outlines.features, ...street] };
}
