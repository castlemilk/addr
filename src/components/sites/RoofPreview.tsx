import { registration } from "@/lib/studio-site";
import { format } from "@/lib/explorer/display";
import { facetColour, roofPaths } from "@/lib/sites/roof";
import type { RoofPlan } from "@/lib/sites/client";

export function facetLabel({data,sunlight}:RoofPlan,i:number) {
  const plane=sunlight?.planes[i];
  return "Roof facet "+(i+1)+" · "+(plane ? format(plane.hours,"h")+" mean sun" : format(data?.catchment.facets[i].planM2,"m²"));
}

export function FacetPaths({paths,result,preview}:{paths:string[];result:RoofPlan;preview?:boolean}) {
  const {active,pick,sunlight}=result;
  return paths.map((d,i)=><path key={i} d={d} fill={sunlight?.planes[i].colour ?? facetColour(i,active)}
    stroke={sunlight && active===i ? "#102729" : "white"} strokeWidth={sunlight && active===i ? (preview ? 1.9 : 3) : .7}
    strokeLinejoin="round" vectorEffect="non-scaling-stroke"
    onClick={preview ? ()=>pick(i) : undefined} style={preview ? {cursor:"pointer"} : undefined}>
    {preview && <title>{facetLabel(result,i)}</title>}
  </path>);
}

/** Place local roof metres in the address frame used by the aerial photographs.
 * A corrected building need not share the address pin or the capture origin. */
export function AerialSun({roof,lon,lat}:{roof:RoofPlan;lon:number;lat:number}) {
  const {data}=roof;
  if (!data || !roof.sunlight || !roof.visible) return null;
  const {dx,dy,scale}=registration(data.origin,lon,lat);
  const paths=roofPaths(data,([east,north])=>[dx+east*scale,dy+north*scale],true);
  return <g data-sun-facet={roof.active} fillOpacity=".81">
    <FacetPaths paths={paths} result={roof} preview/>
  </g>;
}

function drawing(data:NonNullable<RoofPlan["data"]>,outline:boolean) {
  const paths=roofPaths(data,([x,y])=>[x,-y],outline);
  const x=data.points.map(p=>p[0]),y=data.points.map(p=>-p[1]);
  const view=[Math.min(...x)-1,Math.min(...y)-1,Math.max(...x)-Math.min(...x)+2,Math.max(...y)-Math.min(...y)+2];
  return {paths,viewBox:view.join(" ")};
}

export function SunIcon({model,sunlight}:{model:NonNullable<RoofPlan["data"]>;sunlight:NonNullable<RoofPlan["sunlight"]>}) {
  const {paths,viewBox}=drawing(model,true);
  return <svg viewBox={viewBox} width="62" height="48" aria-hidden>
    {paths.map((d,i)=><path key={i} d={d} fill={sunlight.planes[i].colour}/>)}
  </svg>;
}

export function RoofPreview({result}:{result:RoofPlan}) {
  if (!result.data) return null;
  const {paths,viewBox}=drawing(result.data,!!result.sunlight);
  return <svg viewBox={viewBox} role="img" aria-label="Roof facets from above, north up">
    <FacetPaths paths={paths} result={result} preview/>
  </svg>;
}
