import { gridFrame } from "../scenarios/grid";
import { groundAt } from "../scenarios/study";
import type { Assessment } from "../sites/types";
import type { Frame } from "./geometry";
import type { Terrain } from "./types";

/** Sample the same ground as Explorer, with a one-cell exterior collar. The
 * 40 m horizon used for shade is unnecessary for parcel-scale runoff. */
export function designTerrain(frame: Frame, {release}: Assessment): Terrain | undefined {
  if (!frame.site.groundSamples || !release.elevation) return;
  const { origin, bounds:{west,east,south,north} } = frame;
  const base = gridFrame(origin,[[[west,north],[east,north],[east,south],[west,south]]]);
  if (!base) return;
  const sample = groundAt(origin,release.elevation);
  if (!sample) return;
  const { step } = base;
  const grid: Terrain = { origin, step, west:base.west-step, north:base.north+step,
    cols:base.cols+2, rows:base.rows+2, unit:"m", values:[] };
  const scale = 40075016.686/360*Math.cos(origin.lat*Math.PI/180)/release.metresLon;
  for (let row=0; row<grid.rows; row++) {
    for (let col=0; col<grid.cols; col++) {
      const z = sample((grid.west+(col+.5)*step)*scale,grid.north-(row+.5)*step);
      grid.values.push(z!=null && Number.isFinite(z) ? Number(z.toFixed(4)) : null);
    }
  }
  return grid;
}
