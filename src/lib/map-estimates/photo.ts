import type { MapCapture } from "./types";

/** Perpendicular clearance to the four image edges. The axis-aligned
 * bounding box alone also includes the empty corners of a rotated scan. */
export function insidePhoto(x: number, y: number, photo: MapCapture, margin: number) {
  const [[a,b],[c,d],[e,f]] = photo.pixelToMeters;
  const det = a*d-b*c;
  const u = ((x-e)*d-(y-f)*c)/det, v = ((y-f)*a-(x-e)*b)/det;
  return Math.min(u, photo.width-u)*Math.abs(det) > margin*Math.hypot(c,d) &&
    Math.min(v, photo.height-v)*Math.abs(det) > margin*Math.hypot(a,b);
}
