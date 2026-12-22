import path from "node:path";
import type { FeatureCollection, LineString } from "geojson";
import { horizontalMetres, searchScale } from "../geodesy";
import type { Shape } from "../explorer/types";
import { sitePin, type Assessment, type Release, type SiteGeometry } from "../sites/types";
import { boundsOf, clipRoutes, contains, shapeArea, siteFrame, worldGeometry, type Frame, type XY } from "./geometry";
import { verifiedLayer } from "./local-layer";
import { loadOffsets } from "./offsets";
import type { Catchment, ServiceSource, WaterAsset, WaterContext } from "./types";
import { searchBounds, utilitySnapshot } from "./utilities";

export const radiusM=150;
export const waterMetric="grs80-v1";

// Use a conservative search window in both water catalogues. Convert areas
// back to register square metres so a distance update cannot resize a lot.
export function waterFrame(site:Frame["site"],release:Release) {
  const scale=searchScale(release.bounds);
  const frame=siteFrame({site,release:{...release,...scale}});
  const factor=release.metresLon*release.metresLat/(scale.metresLon*scale.metresLat);
  return {...frame,areaM2:(shapes:Shape[])=>shapeArea(shapes)*factor};
}

const layers=[
  ["mw_drain_catchments","Drainage catchments","catchments-waterways-and-drains-subcatchments","2019-12-04","f813d1fbeedcd84d3e1fe4ebc15b7951328d9e60ab65c81daa9b2b21c3eec1c0"],
  ["mw_waterways","Waterways","waterways-centreline","2023-10-03","16486da5e6ad8158c02454eda28917f6544a91c538c123cd59291d1ae53f5fa6"],
  ["mw_retarding_basins","Retarding basins","retarding-basin-assets","2019-10-11","1271c9f62e529edea1846d2cccd187e5982884f77052c5bcbd3e3357b580732e"],
  ["mw_wetlands_lakes","Wetlands and lakes","wetland-and-lake-assets","2023-10-03","e173bef50940af24455cc936ea1021799757601fabcd86bffec5d231fdf43fe2"],
  ["mw_waterway_structures","Waterway structures","waterway-structures","2019-10-08","7a2d923fdbdcf9cbdb2b5b33864cb5470651028e9c1508e349b0b69f420ba67f"],
] as const;

const readLayer=verifiedLayer(data=>{
  const collection:FeatureCollection<SiteGeometry|LineString,Record<string,string>>=JSON.parse(data.toString("utf8"));
  return collection.features.map(({properties,geometry})=>{
    const parts=geometry.type==="LineString" ? [[geometry.coordinates]] :
      geometry.type==="Polygon" ? [geometry.coordinates] : geometry.coordinates;
    return {properties,geometry,bounds:boundsOf(parts as Shape[])};
  });
});

// A district query reads one verified set for every site in the pass.
export function readWaterLayers(directory=path.join(path.dirname(utilitySnapshot),"geojson","Melbourne-Water")) {
  return Promise.all(layers.map(async ([layer,label,slug,sourceDate,sha256])=>{
    const features=await readLayer(path.join(directory,layer+".geojson"),sha256).catch(()=>undefined);
    const source:ServiceSource={
      layer,label,sha256,sourceDate,available:!!features,community:false,provider:"Melbourne Water",
      group:"drainage",retrieved:"2026-12-13",radiusM:layer==="mw_drain_catchments" ? 0 : radiusM,
      sourceCrs:"EPSG:28355",url:"https://discover.data.vic.gov.au/dataset/"+slug,
      credit:"Melbourne Water Corporation. Clipped to the Mooroolbark map window by addr.",
      reuse:"Local review only. Check both the DataVic catalogue and the ArcGIS item terms before reuse.",
      limitations:"Historical mapping. Site overlap and proximity cannot establish a connection, capacity or flood risk.",
    };
    return {source,features:features??[]};
  }));
}

type Geometry=WaterAsset["paths"][number];

// Measure the full source before clipping the display to the selected frame.
export async function measureWater(frame:ReturnType<typeof waterFrame>,regions:Shape[][],records:{geometry:Geometry}[],
  detail:boolean,coverage=false) {
  const features=records.map(({geometry:g}):Geometry=>{
    if (g.type==="Point") return {type:g.type,coordinates:frame.local(g.coordinates)};
    if (g.type==="LineString") return {type:g.type,coordinates:g.coordinates.map(frame.local)};
    if (g.type==="Polygon") return {type:g.type,coordinates:g.coordinates.map(r=>r.map(frame.local))};
    return {type:g.type,coordinates:g.coordinates.map(p=>p.map(r=>r.map(frame.local)))};
  });
  const {west:w,south:s,east:e,north:n}=boundsOf(frame.lots,radiusM);
  const window:Shape=[[[w,s],[e,s],[e,n],[w,n]]];
  const {measureSite}=await loadOffsets();
  const {portions,assets,combined}=measureSite(frame.lots,regions,features,window,radiusM,detail,{
    coverage,distance:(a,b)=>horizontalMetres(frame.world(a),frame.world(b)),
  });
  const limit=searchBounds(frame,radiusM);
  const paths=(geometry:Geometry,outline:Shape[]):Geometry[]=>{
    if (!detail) return [];
    if (geometry.type==="Point") return [geometry];
    if (geometry.type==="LineString") return clipRoutes([geometry.coordinates as XY[]],limit);
    const area=worldGeometry(frame,outline);
    return area ? [area] : [];
  };
  const measurement=({distanceM,endpoints}:NonNullable<typeof assets[number]>):Pick<WaterAsset,"distanceM"|"distanceLine">=>
    endpoints ? {distanceM,distanceLine:{type:"LineString",coordinates:endpoints.map(frame.world)}} : {distanceM};
  return {limit,portions,assets,paths,combined,measurement};
}

// Use the selected address only for the pin. Every area and distance
// below uses the original, unrounded site outline, with all its pieces.
export async function siteWater({site,release,uuid}:Pick<Assessment,"site"|"release"|"uuid">,enabled:boolean,detail:boolean,
  input?:string|Awaited<ReturnType<typeof readWaterLayers>>):Promise<WaterContext> {
  const address=sitePin(site,uuid);
  const empty:WaterContext={available:false,partial:false,addressId:address?.id??0,radiusM,
    catchments:[],nearby:[],sources:[],note:"The local drainage map is unavailable. Site drainage is unknown."};
  if (!enabled || process.env.ADDR_LOCAL_UTILITIES!=="1" || !address) return empty;
  try {
    const frame=waterFrame(site,release);
    const layers=Array.isArray(input) ? input : await readWaterLayers(input);
    const bounds=searchBounds(frame,radiusM+1);
    const data=layers.map(({source,features})=>({source,rows:features.filter(({bounds:b})=>
      b.west<=bounds.east && b.east>=bounds.west && b.south<=bounds.north && b.north>=bounds.south)}));
    const sources=data.map(d=>d.source);
    if (!sources[0].available) return {...empty,sources};
    const regions=data[0].rows.map(({geometry})=>{
      if (geometry.type==="LineString") throw Error("Expected a drainage catchment.");
      return frame.project(geometry);
    });
    const records=data.slice(1).flatMap(({source,rows})=>rows.map(row=>({...row,source})));
    const {portions,assets,limit,paths,measurement}=await measureWater(frame,regions,records,detail);
    const siteArea=frame.areaM2(frame.lots);
    const pin=frame.local([address.lon,address.lat]);
    const catchments=portions.flatMap((part,i):Catchment[]=>{
      const areaM2=frame.areaM2(part);
      if (!(areaM2>0)) return [];
      const p=data[0].rows[i].properties;
      return [{sourceId:String(p.source_id),code:p.SUB_CATCHMENT_NBR,name:p.SUB_CATCHMENT_NAME,
        major:p.MAJOR_CATCHMENT_NAME,basin:p.RIVER_BASIN_CATCHMENT_NAME,atPin:contains(regions[i],pin),
        areaM2,percent:Math.min(100,100*areaM2/siteArea),geometry:detail ? worldGeometry(frame,part) : undefined}];
    }).sort((a,b)=>b.areaM2-a.areaM2);
    if (!siteArea || Math.abs(catchments.reduce((sum,r)=>sum+r.percent,0)-100)>1e-5 ||
        catchments.filter(c=>c.atPin).length!==1) throw Error("Incomplete drainage coverage.");
    const nearby=assets.flatMap((asset,i):WaterAsset[]=>{
      if (!asset) return [];
      const {source,geometry,properties:p}=records[i];
      return [{layer:source.layer,sourceId:String(p.source_id),name:p.ASSET_NAME||p.UNITID||source.label,
        kind:p.UNITTYPE_DESC||p.UNITTYPE||"",...measurement(asset),paths:paths(geometry,asset.outline)}];
    }).sort((a,b)=>a.distanceM-b.distanceM || a.sourceId.localeCompare(b.sourceId));
    const [west,south,east,north]=release.bounds;
    const partial=limit.west<west || limit.east>east || limit.south<south || limit.north>north;
    return {available:true,partial,addressId:address.id,radiusM,sources,catchments,nearby,
      note:"Catchments cover the whole site. Nearby distances use the nearest points on the complete site and feature, measured locally on GRS80. Mapped features do not establish flow paths, pipe connections, storage capacity or flood risk."};
  } catch(error) {
    console.error("Cannot measure the local drainage map",error);
    return empty;
  }
}
