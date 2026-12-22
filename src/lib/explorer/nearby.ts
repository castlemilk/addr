import { searchScale } from "../geodesy";
import { localMercator } from "../local-mercator";
import type { ContextGeometry } from "../surroundings";
import type { PropertyData, Shape } from "./types";

type XY=[number,number];
type Project=(point:number[])=>number[];

export function backdropPath(g:ContextGeometry,project:Project) {
  const path=(points:number[][])=>"M"+points.map(project).join("L");
  if(g.type==="LineString")return path(g.coordinates);
  const polygons=g.type==="Polygon" ? [g.coordinates] : g.coordinates;
  return polygons.flatMap(rings=>rings.map(ring=>path(ring)+"Z")).join("");
}

// Keep the search centred on the original pin, even when the registered
// outline and a second address point extend beyond the search circle.
export function nearbyFrame(data:Pick<PropertyData,"address"|"items"|"pinCheck">,showSite:boolean,
  radius:number,width:number,height:number) {
  const {address,items,pinCheck}=data;
  const {unproject}=localMercator(address);
  const show=showSite ? pinCheck : undefined;
  const site:Shape[]=show ? items.filter(i=>i.group==="lot").map(item=>
    item.rings.map(ring=>ring.map(([x,y])=>unproject(x,y)))) : [];
  return planProjection(address,site,show,radius,width,height);
}

export function planProjection({lon,lat}:Pick<PropertyData["address"],"lon"|"lat">,site:number[][][][],
  check:PropertyData["pinCheck"],radius:number,width:number,height:number) {
  const {metresLon,metresLat}=searchScale([lon,lat,lon,lat]);
  const metric=([x,y]:number[]):XY=>[(x-lon)*metresLon,(lat-y)*metresLat];
  let left=-radius,right=radius,top=-radius,bottom=radius;
  for(const polygon of site)for(const ring of polygon)for(const point of ring) {
    const [x,y]=metric(point);
    left=Math.min(left,x);
    right=Math.max(right,x);
    top=Math.min(top,y);
    bottom=Math.max(bottom,y);
  }
  // Leave the key, north arrow and map link clear of distant sites.
  const expanded=right-left>2*radius || bottom-top>2*radius;
  const scale=Math.min(Math.max(1,width-42)/(right-left),Math.max(1,height-(expanded ? 138 : 94))/(bottom-top));
  const pin:XY=[(-left-right)*scale/2,(-top-bottom)*scale/2];
  const project=(point:number[]):XY=>{
    const [x,y]=metric(point);
    return [pin[0]+x*scale,pin[1]+y*scale];
  };
  const edge=check?.nearestEdge;
  const alternate=check?.vicmapAlternative?.address;
  return {pin,scale,site,project,
    nearest:edge && project([edge.lon,edge.lat]),
    other:alternate && project([alternate.lon,alternate.lat]),
    expanded,
    interval:[20,50,100,200,500,1000].find(step=>step*scale>=21) ?? 1000};
}
