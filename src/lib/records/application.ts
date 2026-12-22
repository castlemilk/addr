import { closed } from "../explorer/display";
import { localMercator } from "../local-mercator";
import { registeredRings } from "../studio-site";
import type { PropertyRoof } from "../property-roof";
import { roofSolid } from "../roof-solid";
import type { Reading } from "./types";

const near = (a:number,b:number) => Math.abs(a-b) < 1e-6*Math.max(1,Math.abs(a),Math.abs(b));

// An observed peak fixes the vertical datum of the eaves and folds together.
// Keep all horizontal vertices, pitch and the foundation in their original positions.
export function withRoofHeight(roof:PropertyRoof, peak:number, expected:number): PropertyRoof | undefined {
  if (!Number.isFinite(peak) || peak<=0 || peak>150 || !Number.isFinite(expected)) return;
  const original=roof.building;
  const before=roofSolid(original);
  if (!before || !near(before.measurements.peak,expected)) return;
  const delta=peak-before.measurements.peak;
  const building={...original,height:peak,
    eaveHeight:original.eaveHeight+delta,ridgeHeight:original.ridgeHeight+delta,
    rooflineParts:original.rooflineParts?.map(face=>({...face,z:face.z.map(z=>z+delta)}))};
  if (!(building.eaveHeight>0 && building.ridgeHeight>0)) return;
  const after=roofSolid(building);
  if (!after || before.registered!==after.registered ||
    after.groups.roof.some(i=>!(after.points[i][2]>0))) return;
  const a=before.measurements,b=after.measurements;
  if (!near(b.peak,peak) || !near(a.plan,b.plan) || !near(a.surface,b.surface) || !near(a.pitch,b.pitch) ||
    !near(b.volume,a.volume+a.plan*delta)) return;
  const aerial=roof.aerial?.building===original ? {...roof.aerial,building} : roof.aerial;
  return {...roof,building,aerial,correction:roof.correction===original ? building : roof.correction,
    source:roof.source+" · Fieldwork height"};
}

// Map meshes are loaded separately from the property reader. Require the
// same outline, label and source height before using its application.
export function mapRoof(roof:PropertyRoof|null, address:{lon:number;lat:number}, row?:Reading) {
  if (!roof || row?.applied?.effect!=="roof" || row.key!=="roof.height" || row.source!==roof.source ||
    row.original==null || row.geometry?.type!=="Polygon") return roof;
  const frame=localMercator(address);
  const outline=registeredRings(roof.building,address.lon,address.lat)
    .map(r=>r.map(([x,y])=>frame.unproject(x,y))).map(closed);
  const points=row.geometry.coordinates;
  if (points.length!==outline.length || outline.some((r,i)=>r.length!==points[i].length ||
    r.some(([x,y],j)=>Math.abs(x-points[i][j][0])>1e-9 || Math.abs(y-points[i][j][1])>1e-9))) return roof;
  return withRoofHeight(roof,Number(row.applied.value),Number(row.original)) ?? roof;
}

// Published, dated and legal dimensions remain unchanged. Only these current
// estimates can replace property summary metrics or measured feature heights.
const metrics = new Set(["solar","pool","crowns","canopy","strip","frontage","width","remaining",
  "green","dark","paths","crossings"]);
export function applicationEffect({key,unit,kind,geometry}:Pick<Reading,"key"|"unit"|"kind"|"geometry">,value:string) {
  if (key==="roof.height") return "roof";
  if (key.startsWith("metric.") && metrics.has(key.slice(7))) return "metric";
  // A survey point and a canopy polygon both have a trees.*.height key.
  // Only a measured footprint can change the live feature in a model.
  if (geometry?.type==="Polygon" && /^(trees|buildings|objects)\.[a-z0-9]+\.height$/.test(key) &&
    kind==="number" && unit==="m" && Number(value)>0 && Number(value)<=150) return "feature";
  return "record";
}

export const effects = {
  roof:"Changes the 3D peak, eaves, walls and volume. Keeps the footprint and pitch.",
  metric:"Changes this address’s summary measurement. Suburb comparisons retain the source survey.",
  feature:"Changes the measured feature height in Explorer and its property layer. The original trace stays intact.",
  record:"Adds an effective reading to the address record. Source maps, official records and calculations stay unchanged.",
};
