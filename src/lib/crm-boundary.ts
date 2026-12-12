import type { Polygon, MultiPolygon } from "geojson";
import { metricPolygonIssues } from "./scene-types";

export type Point = [number, number];
export type Boundary = {
  type: "Polygon" | "MultiPolygon";
  // All editable rings are open. The closing coordinate is added only at export.
  parts: Point[][][];
};

const point = (p: unknown): p is Point => Array.isArray(p) && p.length === 2 &&
  p.every(Number.isFinite) && Math.abs(p[0]) <= 180 && Math.abs(p[1]) <= 90;
function closed(ring: unknown): ring is Point[] {
  return Array.isArray(ring) && ring.length >= 4 && ring.every(point) &&
    ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1];
}

export function readBoundary(json: string): Boundary | null {
  try {
    const { type, coordinates } = JSON.parse(json);
    if (type !== "Polygon" && type !== "MultiPolygon") return null;
    const parts: Point[][][] = type === "Polygon" ? [coordinates] : coordinates;
    if (!Array.isArray(parts) || !parts.length ||
      !parts.every(part => Array.isArray(part) && part.length && part.every(closed))) return null;
    return { type, parts: parts.map(part => part.map(ring => ring.slice(0, -1))) };
  } catch {
    return null;
  }
}

export function exportBoundary({ parts, type }: Boundary): Polygon | MultiPolygon {
  const closed = parts.map(part => part.map(ring => [...ring, ring[0]]));
  return type === "Polygon" ? { type, coordinates: closed[0] } : { type, coordinates: closed };
}

export function replaceRing(boundary: Boundary, part: number, ring: number, points: Point[]): Boundary {
  const parts = boundary.parts.slice();
  parts[part] = parts[part].slice();
  parts[part][ring] = points;
  return { ...boundary, parts };
}

export function boundaryIssue(boundary: Boundary) {
  for (const part of boundary.parts) {
    if (!part.every(ring => ring.length >= 3 && ring.every(point))) return "Each ring needs at least three valid map points.";
    const [originX, originY] = part[0][0];
    const east = 111320 * Math.cos(originY * Math.PI / 180);
    const [outside, ...holes] = part.map(ring => ring.map(([x,y]): Point =>
      [(x - originX) * east, (y - originY) * 111320]));
    const issue = metricPolygonIssues(outside, holes)[0];
    if (issue) return issue;
  }
  return null;
}
