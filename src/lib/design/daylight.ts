import { addressByKey } from "../address-details";
import { propertyContext, type PropertyContext } from "../explorer/property";
import { DETAIL_RADIUS } from "../map-estimates/types";
import { reach, type Field } from "../scenarios/grid";
import { sunlight, sunPosition } from "../scenarios/simulate";
import { prepare } from "../scenarios/study";
import { siteModelKey, type Assessment } from "../sites/types";
import { registration } from "../studio-site";
import type { Frame } from "./geometry";
import { centre, type Surface } from "./runoff";
import { shadeHours } from "./shadow";
import type { Shade, SunInput } from "./types";

// The district register and the imagery can have different origins, scales
// and pins. Look up each design centre in the same metre grid as Sun and
// shade. Keep a full ray's length of terrain even at clipped edge cells.
function align(surface:Surface,frame:Frame,field:Field) {
  const {frame:{origin,west,north,step},stride,margin,ground} = field;
  const border = Math.ceil(reach/step);
  const pairs = [];
  for (const {i,area,covered} of surface.cells) {
    if (area-covered<1e-7) continue;
    const [lon,lat] = frame.world(centre(surface.grid,i));
    const {dx,dy} = registration({lon,lat},origin.lon,origin.lat);
    const col = Math.floor((dx-west)/step)+margin;
    const row = Math.floor((north-dy)/step)+margin;
    if (col<border || row<border || col+border>=stride || row+border>=ground.length/stride ||
        Math.hypot(dx,dy)+reach>DETAIL_RADIUS) return;
    pairs.push({i,index:row*stride+col});
  }
  return pairs;
}

/** Compare against the same roof selection and tree scan as the visible
 * model. Preserve the requested address on the outer response. Never infer
 * a match from a coincident pin or a shared site. */
export async function existingShade(context:PropertyContext,assessment:Assessment,frame:Frame,
  surface:Surface,sun:SunInput,detail:boolean,signal:AbortSignal):Promise<Shade> {
  const {release}=assessment;
  const source=siteModelKey(assessment);
  const shade:Shade = {uuid:source,samples:[],unavailable:""};
  const missing = (unavailable:string)=>({...shade,unavailable});
  const found = addressByKey(source);
  if ("error" in found || found.address.uuid!==source) return missing("The matched address is unavailable.");
  const full = await propertyContext(found.address,signal,found.district);
  if (full.surfaceKey!==context.surfaceKey) return missing("The imagery and site outlines do not match.");
  if (full.data.elevation?.version!==release.elevation) return missing("The surrounding terrain release does not match this site.");
  const {field,evidence,unavailable,screenIssue} = prepare(full);
  shade.evidence = evidence;
  if (!field || unavailable || screenIssue) return missing(unavailable || screenIssue || "Surrounding shade is unavailable.");
  const lookup = align(surface,frame,field);
  if (!lookup) return missing("The 40 m neighbourhood is incomplete at the site edge.");
  const times = detail ? (["summer","winter"] as const).flatMap(season=>shadeHours.map(hour=>({season,hour}))) :
    [{season:sun.season==="winter" ? "winter" as const : "summer" as const,hour:sun.hour}];
  for (const {season,hour} of times) {
    const position = sunPosition(frame.origin,season,hour);
    if (position.altitude<=0) continue;
    const sample = sunlight(field,position);
    const cells = new Array<string>(surface.grid.values.length).fill("-");
    for (const {i,index} of lookup) {
      const {view} = sample(index);
      cells[i] = view===2 ? "S" : view===1 ? "T" : "B";
    }
    shade.samples.push({season,hour,cells:cells.join("")});
  }
  return shade;
}
