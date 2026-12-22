import { pinDistance } from "./address-matches";
import { addressParts, mapLink } from "./explorer/display";
import { backdropPath, planProjection } from "./explorer/nearby";
import { explorerLink, SAMPLE_ADDRESS } from "./explorer/street";
import { getAddressById } from "./geo-engine";
import { compareDistrictPin } from "./mooroolbark";
import { propertyMapping } from "./property-register";
import { stormwaterAt } from "./stormwater";
import { gapLabel } from "./stormwater-view";
import { surroundingsAt } from "./surroundings";
import { roadLabels, type VicmapFeature } from "./surroundings-view";

const examples={
  parcels:SAMPLE_ADDRESS.uuid,
  pins:"60aa7490-c2a0-4154-ab05-732cedc0a658",
  drains:"b865485a-4e90-4bcd-9caf-9494a9d02754",
};
type Example=keyof typeof examples;
const width=524,height=418;
const round=(n:number)=>Math.round(n*10)/10;

// Build small display paths from the same checked records as Explorer.
// No imagery, private utilities or full neighbourhood model is sent here.
async function sample(kind:Example) {
  const address=getAddressById(examples[kind]);
  if(!address)return;
  const context=await surroundingsAt(address);
  if(!context)return;
  const {summary,rows}=context;
  const drains=kind==="drains" ? await stormwaterAt(address) : undefined;
  const mapping=kind!=="drains" ? propertyMapping(address) : undefined;
  const check=mapping && await compareDistrictPin(address,mapping,context);
  const shape=mapping?.outlines.features.find(f=>f.properties?.role==="property")?.geometry;
  const site=shape?.type==="Polygon" ? [shape.coordinates] : shape?.type==="MultiPolygon" ? shape.coordinates : [];
  const radius=drains?.summary.radiusM ?? summary.radiusM;
  const frame=planProjection(address,site,check ?? undefined,radius,width,height);
  const point=(p:number[])=>frame.project(p).map(round);
  const paths={lots:"",roads:"",lines:"",active:"",site:"",pipes:""};
  const streets:VicmapFeature[]=[];
  for(const {record,geometry} of rows) {
    const path=backdropPath(geometry,point);
    if(geometry.type==="LineString") {
      paths.lines+=path;
      streets.push({type:"Feature",geometry,properties:{addressUuid:address.uuid,surrounding:record}});
    } else if(record.layer==="parcel_view") {
      paths.lots+=path;
      if(record.relation==="inside")paths.active+=path;
    } else paths.roads+=path;
  }
  if(site.length)paths.site=backdropPath({type:"MultiPolygon",coordinates:site},point);
  const pits:number[][]=[];
  for(const {geometry} of drains?.rows ?? []) {
    if(geometry.type==="Point")pits.push(point(geometry.coordinates));
    else paths.pipes+=backdropPath(geometry,point);
  }
  const {pin,other,nearest,scale}=frame;
  const labels=roadLabels(streets,point,width,height,other ? [...pits,other] : pits,address.street,pin);
  const {street,place}=addressParts(address.full_address);
  const common={kind,street,place,paths,labels,pits,pin,other,nearest,width,height,radius,scale,
    plan:explorerLink(address)+"&nearby=1"+(check ? "&siteOutline=1" : ""),
    map:mapLink({address})+"&surroundings=all"+(drains ? "&stormwater=both" : "&pinDistance=1")};
  if(kind==="drains") {
    const d=drains?.summary;
    if(d?.nearestPitM==null || d.nearestPipeM==null)return;
    return {...common,title:"Which drains are nearby?",
      description:"The council map shows "+d.pits+" pits and "+d.pipes+" drainpipes within "+radius+" m of the pin. A nearby pipe alone cannot confirm a connection.",
      facts:[["Nearest pit",gapLabel(d.nearestPitM)],["Nearest pipe",gapLabel(d.nearestPipeM)]]};
  }
  if(!check || !site.length)return;
  if(kind==="pins") {
    if(check.relation!=="outside" || !check.vicmapAlternative?.address || !other)return;
    const search=check.vicmapAlternative.nearby;
    const description=search ?
      "Within "+search.radiusM+" m, the local pin finds "+(search.localOnly.length+search.shared.length)+
      " parcel and road records. The Vicmap pin finds "+(search.vicmapOnly.length+search.shared.length)+
      ". The searches share "+search.shared.length+" records." :
      "Two records share this address. The local pin falls outside the registered site. The Vicmap pin is inside.";
    return {...common,title:"Which pin should you use?",description,
      facts:[["Outside the site",pinDistance(check.edgeDistanceM)],["Between pins",pinDistance(check.vicmapAlternative.separationM)]]};
  }
  const road=rows.find(r=>r.record.layer==="road_casement_polygon")?.record;
  if(check.relation!=="inside" || !road || road.relation!=="nearby" || !paths.active)return;
  return {...common,title:"Where does the site end?",
    description:"See how the property fits among nearby parcels and roads. The address pin sits "+pinDistance(check.edgeDistanceM)+" inside the nearest edge.",
    facts:[["Parcels within "+radius+" m",String(summary.parcels)],["To road casement",pinDistance(road.distanceM)]]};
}

export type NearbyExample=NonNullable<Awaited<ReturnType<typeof sample>>>;
export async function nearbyExamples() {
  // Keep any unavailable or materially changed example off the public page.
  const values=await Promise.all((Object.keys(examples) as Example[]).map(kind=>sample(kind).catch(()=>undefined)));
  return values.filter((entry):entry is NearbyExample=>!!entry);
}
