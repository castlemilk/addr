import { verifiedLayer } from "./local-layer";
import path from "node:path";
import type { FeatureCollection, LineString, Point } from "geojson";
import { boundsOf, type Bounds, type XY } from "./geometry";
import { communityFields, utilityAttributes } from "./utility-fields";
import type { ServiceSource } from "./types";

// Separate files, provenance and failure boundaries. A mapped way could
// represent a cable. Never infer its height, connectivity or supply status.
const layers = [
  ["osm_power_poles","osmPoles","Power pole","0aa530ab9b7669aded099fd87ab919e3830cc41ef574339170fe6eb94de9fafb"],
  ["osm_power_ways","osmPower","Power line or cable","6915eb040ecf85cf92267463986dc4cb7629a5ba2ac26d8af1342e6ce5ad4597"],
  ["osm_drains","osmDrains","Mapped drain","1d45cb1ed770c46c4b18bc19f9d1f19871f96a357788805be0079e9dc15ba191"],
  ["osm_drain_covers","osmCovers","Drain cover","7ae279c7982a432bfbb1b1ae6848c7c9fb576f133ff2cd2f99ba1153ce893beb"],
] as const;

function parse(data: Buffer) {
  const collection: FeatureCollection<Point | LineString,Record<string,string>> = JSON.parse(data.toString("utf8"));
  return collection.features.map(({geometry,properties})=>{
    const points = (geometry.type==="Point" ? [geometry.coordinates] : geometry.coordinates) as XY[];
    return { bounds:boundsOf([[points]]), points, sourceId:properties.source_id,
      attributes:utilityAttributes(communityFields,properties) };
  });
}

const verified=verifiedLayer(parse);

export function communityCandidates(directory:string, window:Bounds, retrieved:string) {
  return Promise.all(layers.map(async ([layer,group,label,sha256])=>{
    const file = path.join(directory,"community","OpenStreetMap",layer+".geojson");
    const features = await verified(file,sha256).catch(()=>undefined);
    const source:ServiceSource = {
      layer, group, label, sha256, retrieved, community:true, available:!!features, radiusM:30,
      provider:"OpenStreetMap", sourceDate:"2026-12-13T06:14:21Z", sourceCrs:"EPSG:4326",
      url:"https://www.openstreetmap.org/copyright", credit:"© OpenStreetMap contributors", reuse:"ODbL 1.0",
      limitations:"Volunteer mapping is incomplete and unverified. Excluded from service counts and proposal checks.",
    };
    const candidates = features?.filter(({bounds:b})=>b.east>=window.west && b.west<=window.east &&
      b.north>=window.south && b.south<=window.north) ?? [];
    return {source,candidates};
  }));
}
