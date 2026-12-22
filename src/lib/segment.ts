import type { ScenePoint as XY } from "./scene-types";

export const lerp = (a: XY, b: XY, t: number): XY => [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t];

export function nearestOnSegment(p: XY, a: XY, b: XY) {
  const dx = b[0]-a[0], dy = b[1]-a[1];
  const t = ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy || 1);
  return lerp(a,b,Math.max(0,Math.min(t,1)));
}
