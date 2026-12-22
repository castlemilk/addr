import type { FeatureCollection, MultiPolygon } from "geojson";
import type { AreaSummary } from "./service-areas";

export type AreaRecord=AreaSummary["areas"][number];
export type AreaMap=FeatureCollection<MultiPolygon,{serviceArea:AreaRecord;addressUuid:string}> & {
  uuid:string;serviceAreas:AreaSummary;
};
export const areaRoles={
  electricity:{name:"Electricity",source:"Electricity distributor"},
  retail:{name:"Water retailer",source:"Melbourne Water Retailer"},
  urban:{name:"Urban water",source:"Urban Water Corporation"},
  metro:{name:"Metro water",source:"Melbourne Water Corporation"},
  rural:{name:"Rural water",source:"Rural Water Corporation"},
};

export type AreaRole=keyof typeof areaRoles;
export const areaRole=(value:string|null)=>value && Object.hasOwn(areaRoles,value) ? value as AreaRole : undefined;
export const forRole=(areas:AreaRecord[],role:AreaRole)=>areas.filter(a=>a.role===areaRoles[role].source);

export function rolesAt(data:AreaSummary,role:AreaRole){
  const inFrame=forRole(data.areas,role);
  const atPin=inFrame.filter(a=>a.relation!=="nearby");
  const boundary=atPin.some(a=>a.relation==="boundary");
  const status=boundary ? "On a mapped boundary" : atPin.length>1 ? "Overlapping areas" : !atPin.length ? "No match at pin" : "";
  return {inFrame,atPin,status};
}

// Assign a stable colour per source record. Adjacent Melbourne service areas
// need contrasting colours even if a neighbour appears first in one window.
const colours:Record<string,string>={
  "electricity_distributor/1":"#3463bb","electricity_distributor/2":"#a0508d",
  "electricity_distributor/5":"#327658","electricity_distributor/6":"#873994","electricity_distributor/7":"#c35213",
  "water_corp/14":"#0b7977","water_corp/16":"#923e9a","water_corp/23":"#9a5513",
  "water_corp/17":"#517733","water_corp/22":"#2267a1",
};
export const areaColour=(r:AreaRecord)=>colours[r.layer+"/"+r.id] ?? "#395b72";

/** Draw actual shared boundaries. The edges of the downloaded window are artificial. */
export function areaShapes(map:AreaMap,role:AreaRole) {
  const [w,s,e,n]=map.serviceAreas.bounds;
  const output:FeatureCollection={type:"FeatureCollection",features:[]};
  for(const feature of map.features) {
    const record=feature.properties.serviceArea;
    if(record.role!==areaRoles[role].source) continue;
    const properties={name:record.name,colour:areaColour(record),relation:record.relation};
    output.features.push({type:"Feature",geometry:feature.geometry,properties});
    const lines:number[][][]=[];
    for(const polygon of feature.geometry.coordinates) for(const ring of polygon) {
      let path:number[][]=[];
      for(let i=1;i<ring.length;i++){
        const a=ring[i-1],b=ring[i];
        if((a[0]===b[0] && (a[0]===w || a[0]===e)) || (a[1]===b[1] && (a[1]===s || a[1]===n))) {
          path=[];
          continue;
        }
        if(!path.length){path=[a];lines.push(path);}
        path.push(b);
      }
    }
    if(lines.length) output.features.push({type:"Feature",properties,geometry:{type:"MultiLineString",coordinates:lines}});
  }
  return output;
}
