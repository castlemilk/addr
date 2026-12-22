import type { Feature, LineString, MultiLineString, Point } from "geojson";
import { searchScale } from "../geodesy";
import type { SiteGeometry } from "../sites/types";
import type { DesignDetail, WaterAsset, WaterContext } from "./types";

function featureGeometry(paths:WaterAsset["paths"]):SiteGeometry|Point|LineString|MultiLineString|undefined {
  if (paths.length===1) return paths[0];
  const lines=paths.filter(p=>p.type==="LineString");
  if (lines.length && lines.length===paths.length) {
    return {type:"MultiLineString",coordinates:lines.map(p=>p.coordinates)};
  }
}

// Export the checked layers for the current view. A GIS
// import may discard collection metadata, so repeat the source, units,
// scale and coverage on each row. Never serialise the enclosing design.
export function drainageFile(data:DesignDetail,water:WaterContext,near:boolean,hidden:string[],maxDistance=water.radiusM) {
  if (!water.available || !water.addressId) return;
  const {metresLon,metresLat}=data.assessment.release;
  const sources=water.sources.filter(s=>(s.radiusM>0)===near && !hidden.includes(s.layer));
  const hydro=sources[0]?.group==="hydro";
  const catalog=new Map(sources.filter(s=>s.available).map(s=>[s.layer,s]));
  const features:Feature[]=[];
  const properties=(layer:string,sourceId:string)=>{
    const source=catalog.get(layer)!;
    return {
      sitePfi:data.sitePfi,addressPfi:water.addressId,snapshot:data.snapshot,
      layer,source_id:sourceId,source_date:source.sourceDate,retrieved:source.retrieved,
      url:source.url,source_sha256:source.sha256,source_crs:source.sourceCrs,
      credit:source.credit+" Site reference © State of Victoria (Vicmap).",reuse:source.reuse,
      limitations:source.limitations,metres_per_deg_lon:metresLon,metres_per_deg_lat:metresLat,
      partial_window:near && water.partial,
    };
  };
  if (near) {
    const window=searchScale(data.assessment.release.bounds);
    for (const row of water.nearby) {
      if (!catalog.has(row.layer) || row.distanceM>maxDistance) continue;
      const geometry=featureGeometry(row.paths);
      if (!geometry) return;
      features.push({type:"Feature",id:row.layer+"/"+row.sourceId,geometry,properties:{
        ...properties(row.layer,row.sourceId),kind:"nearby",name:row.name,asset_type:row.kind,
        distance_method:"GRS80 midpoint",area_scale:"site register",
        clip_metres_per_deg_lon:window.metresLon,clip_metres_per_deg_lat:window.metresLat,
        ...(row.vicmap && {hydro_version:data.hydroVersion,ufi:row.vicmap.ufi,pfi:row.vicmap.pfi,
          feature_type_code:row.vicmap.code,feature_quality_id:row.vicmap.qualityId,create_date_ufi:row.vicmap.created}),
        ...(row.distanceLine && {
          site_nearest_lon:row.distanceLine.coordinates[0][0],site_nearest_lat:row.distanceLine.coordinates[0][1],
          feature_nearest_lon:row.distanceLine.coordinates[1][0],feature_nearest_lat:row.distanceLine.coordinates[1][1],
        }),
        ...(row.sitePart && {site_overlap_m2:row.sitePart.areaM2,site_overlap_pct:row.sitePart.percent}),
        distance_m:row.distanceM,max_distance_m:maxDistance,radius_m:water.radiusM,clip:"Site bounds plus radius",
      }});
    }
  } else if (!hidden.includes("catchments") && catalog.has("mw_drain_catchments")) {
    for (const row of water.catchments) {
      if (!row.geometry) return;
      features.push({type:"Feature",id:"mw_drain_catchments/"+row.sourceId,geometry:row.geometry,properties:{
        ...properties("mw_drain_catchments",row.sourceId),kind:"catchment",code:row.code,name:row.name,
        major:row.major,basin:row.basin,at_pin:row.atPin,area_m2:row.areaM2,site_percent:row.percent,clip:"Registered site",
      }});
    }
  }
  if (!features.length) return;
  return {
    type:"FeatureCollection" as const,features,sources,
    note:water.note+(hydro ? " Record dates do not verify current conditions." :
      " Zero includes a boundary touch. Local review only."),
  };
}

// Keep the dissolved site intersection separate from nearby records so
// an import never counts the same polygon twice.
export function hydroOverlapFile(data:DesignDetail,water:WaterContext,version:string):Feature|undefined {
  const source=water.sources.find(s=>s.layer==="waterbodies");
  if (!source?.available || !water.hydroOutline || !water.hydroArea?.features) return;
  const rows=water.nearby.filter(row=>row.sitePart?.features);
  return {type:"Feature",id:"hydro/"+data.sitePfi,geometry:water.hydroOutline,properties:{
    kind:"mapped_water_inside_site",sitePfi:data.sitePfi,addressPfi:water.addressId,snapshot:data.snapshot,
    hydro_version:version,area_m2:water.hydroArea.areaM2,site_percent:water.hydroArea.percent,
    source_count:rows.length,source_ids:rows.map(row=>row.sourceId).join(" | "),
    ufis:rows.map(row=>row.vicmap?.ufi).join(" | "),pfis:rows.map(row=>row.vicmap?.pfi).join(" | "),
    url:source.url,source_sha256:source.sha256,retrieved:source.retrieved,source_crs:source.sourceCrs,
    credit:source.credit+" Site reference © State of Victoria (Vicmap).",reuse:source.reuse,
    metres_per_deg_lon:data.assessment.release.metresLon,metres_per_deg_lat:data.assessment.release.metresLat,
    limitations:"Union of mapped water areas inside the lot. Water depth and flooding are unknown.",
  }};
}
