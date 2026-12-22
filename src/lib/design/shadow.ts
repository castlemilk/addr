import { sunPosition } from "../scenarios/simulate";
import { contains, intersections, type Frame, type XY } from "./geometry";
import { centre, openArea, type Surface } from "./runoff";
import { at, rad, spaced } from "./scene";
import type { Shade, Sun, SunInput, Terrain } from "./types";

export const shadeHours = [9,10,11,12,13,14,15,16];
export type Shadow = { sun: Sun; mask: number[]; existing?:string };

export function roofLevel(grid: Terrain | undefined, ring: XY[], heightM: number) {
  if (!grid || !ring.length) return null;
  let peak = -Infinity;
  for (const p of spaced(ring,grid.step)) {
    const z = at(grid,p);
    if (z==null) return null;
    peak = Math.max(peak,z);
  }
  grid.values.forEach((value,i)=>{
    if (value!=null && value>peak && contains([[ring]],centre(grid,i))) peak = value;
  });
  return peak+heightM;
}

/** Cast a ray towards the sun from each open patch. Intersect the solid
 * sides as well as the cap, including when the cap is beyond the lot.
 * Keep the absolute shadow, then partition it where a matching baseline
 * exists. Incomplete coverage cannot establish zero new shade. */
export function proposalShadow(frame: Frame, terrain: Terrain | undefined, surface: Surface | undefined,
  ring: XY[], extra: Float64Array | undefined, input: SunInput, shade?:Shade | null): Shadow {
  const {azimuth,altitude} = sunPosition(frame.origin,input.season==="winter"?"winter":"summer",input.hour);
  const topAhd = roofLevel(terrain,ring,input.heightM);
  const sun: Sun = {...input,azimuth,altitude,topAhd,shadowM2:null};
  const mask:number[] = [];
  if (!surface || !extra || topAhd==null || altitude<=0) return {sun,mask};
  const east = Math.sin(azimuth*rad)/Math.tan(altitude*rad);
  const north = Math.cos(azimuth*rad)/Math.tan(altitude*rad);
  const baseline = !shade?.unavailable && shade?.samples.find(s=>s.season===input.season && s.hour===input.hour);
  let existing = baseline && baseline.cells.length===surface.grid.values.length ? baseline.cells : undefined;
  let total = 0, addedM2 = 0, overlapM2 = 0, treeM2 = 0;
  for (const cell of surface.cells) {
    const {i} = cell;
    const open = openArea(cell,extra);
    if (open<1e-7) continue;
    const p = centre(surface.grid,i), dz = topAhd-surface.grid.values[i]!;
    if (dz<=0 || contains([[ring]],p)) continue;
    const q:XY = [p[0]+east*dz,p[1]+north*dz];
    if (ring.some((a,k)=>intersections(p,q,a,ring[(k+1)%ring.length]).length>0)) {
      mask.push(i);
      total += open;
      const code = existing?.[i];
      if (code==="S") addedM2 += open;
      else if (code==="B" || code==="T") {
        overlapM2 += open;
        if (code==="T") treeM2 += open;
      } else existing = undefined;
    }
  }
  sun.shadowM2 = total;
  if (existing) sun.impact = {addedM2,overlapM2,treeM2};
  return {sun,mask,existing};
}
