import type { Geometry } from "geojson";
import type { Address } from "../geo-engine";
import { projectPolygons, registration } from "../studio-site";
import { overlapArea, planArea } from "../roof-surface";
import type { ScenePoint } from "../scene-types";
import type { Frontage } from "./street";
import type { Item, Shape, SurveyTree } from "./types";

export function localPoint(origin: Pick<Address,"lon"|"lat">, lon: number, lat: number): ScenePoint {
  const { dx, dy } = registration({lon,lat}, origin.lon, origin.lat);
  return [dx,dy];
}

export function outlines(geometry: Geometry, origin: Address) {
  return projectPolygons(geometry, origin.lon, origin.lat);
}

export function areaOf([outer, ...holes]: Shape) { return planArea(outer, holes); }

export function intersection(shapes: Shape[]) {
  const measure = shapes.map(([outer, ...holes]) => overlapArea(outer, holes));
  return ([outer, ...holes]: Shape) => measure.reduce((area, clip) => area + clip(outer,holes),0);
}

export function elevationItems(elevation:import("../elevation").SiteElevation | undefined, origin: Address): Item[] {
  if (!elevation) return [];
  const local=(points:ScenePoint[])=>points.map(([lon,lat])=>localPoint(origin,lon,lat));
  const sections=elevation.profiles.map((profile,index):Item=>({
    key:"profile-"+index,group:"elevation",kind:"profile",shape:"line",rings:[local(profile.ends)],
    label:profile.street ? "From street boundary" : elevation.bearing==null ? "Across the lot" : "Along slope",source:"Vicmap interpolation",
    lotShare:1,length:profile.length,notes:"Historical ground estimates in metres above Australian Height Datum.",
    facts:[{name:"Start",value:profile.samples[0],unit:"m AHD"},
      {name:"End",value:profile.samples.at(-1)!,unit:"m AHD"}],
  }));
  for (const {z,lines} of elevation.contours) {
    lines.forEach((line,i)=>{
      const points=local(line);
      const length=points.slice(1).reduce((sum,[x,y],j)=>sum+Math.hypot(x-points[j][0],y-points[j][1]),0);
      sections.push({
        key:"contour-"+z+"-"+i, group:"elevation",kind:"contour",shape:"line",rings:[points],lotShare:1,length,
        label:z+" m AHD contour",source:"Vicmap Elevation",facts:[{name:"Elevation",value:z,unit:"m AHD"}],
        notes:"Historical source contour clipped to the lot.",
      });
    });
  }
  return sections;
}

export function streetItems(street: Frontage[], origin: Address): Item[] {
  const items: Item[] = [];
  const local = (line: ScenePoint[]) => line.map(([lon,lat]) => localPoint(origin,lon,lat));
  const polygon = (ring: ScenePoint[]) => [local(ring.slice(0,-1))];
  street.forEach(({ name, roadId, front, strip, length, trail, reading }, i) => {
    const base = { group: "street" as const, source: "Vicmap road reserve" };
    const key = "side-" + i;
    const side = street.length > 1 ? " · " + (i + 1) : "";
    items.push({ ...base, key, kind: strip ? "strip" : "frontage",
      label: (strip ? "Nature strip" : "Frontage") + side,
      shape: strip ? undefined : "line", rings: strip ? polygon(strip.outline) : [local(front)],
      segments: strip ? [local(front),local(strip.roadEdge)] : undefined,
      length, area: strip?.area, width: strip?.width, source: strip ? "Aerial estimate" : base.source,
      facts: [{ name:"Road", value:name }, { name:"Road ID", value:String(roadId) }],
      notes: strip ? "From the lot to the detected road edge. Includes paving and possible overhanging trees. Outside the lot."
        : reading === "unavailable" ? "No complete photo for this frontage. Only the lot edge is shown."
        : "The photo does not support a reliable road edge. Width and area are unknown." });
    if (strip?.pathOutline && strip.path) items.push({
      ...base, key: key + "-path", kind:"path", label:"Possible footpath" + side,
      source:"Aerial estimate", rings:polygon(strip.pathOutline), length, width: strip.path[1] - strip.path[0],
      area:strip.pathArea, facts:[{name:"Offset from lot",value:strip.path[0],unit:"m"}],
      notes: "A continuous band of paving parallel to the street. Part of the gross strip area.",
    });
    strip?.crossingOutlines.forEach((ring,j) => {
      const [a,b] = strip.crossings[j];
      const pathWidth = strip.path ? strip.path[1] - strip.path[0] : 0;
      items.push({ ...base, key: key + "-crossing-" + j, kind:"crossing", label:"Possible driveway crossing " + (j+1) + side,
        source:"Aerial estimate", rings:polygon(ring), width:b-a, length:strip.width, area:(b-a)*strip.width,
        facts:[{name:"Outside the path",value:(b-a)*(strip.width-pathWidth),unit:"m²"}],
        notes:"This paved band continues from the lot to the road. Path intersections count once in the breakdown." });
    });
    if (trail) items.push({ ...base, key:key+"-trail", kind:"trail", label:"Mapped trail" + side,
      shape:"line", rings:[local(trail)], length, source:"Vicmap Transport",
      notes:"Approximate alignment from the mapped trail. The path visible on the photo may be offset." });
  });
  return items;
}

export function surveyItems(points: SurveyTree[] | null, street: boolean, origin: Address): Item[] {
  return (points ?? []).map(({ ufi, lon, lat, radius, height }, i) => ({
    key:"survey-"+ufi, group:"survey", kind:street ? "streetPoint" : "lotPoint",
    label:(street ? "Strip" : "Lot") + " tree point " + (i + 1),
    shape:"point", rings:[[localPoint(origin,lon,lat)]], radius:radius ?? undefined, height:height ?? undefined,
    source:"Vicmap Tree Urban", facts:[{name:"Survey ID", value:ufi}],
    notes:"Historical position from 2019. " + (height == null ? "No height is recorded." : "Height is based on 2017–18 LiDAR."),
  }));
}
