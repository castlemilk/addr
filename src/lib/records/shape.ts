import type { Geometry, Position } from "../annotations/model";

function validPosition(point: unknown): point is Position {
  return Array.isArray(point) && point.length === 2 && point.every(Number.isFinite) &&
    Math.abs(point[0]) <= 180 && Math.abs(point[1]) <= 90;
}

function validLine(line: unknown): line is Position[] {
  return Array.isArray(line) && line.length >= 2 && line.length <= 10_000 && line.every(validPosition);
}

function validRing(ring: unknown): ring is Position[] {
  if (!validLine(ring) || ring.length < 4) return false;
  const last = ring[ring.length - 1];
  if (ring[0][0] !== last[0] || ring[0][1] !== last[1]) return false;
  let area = 0;
  for (let i = 1; i < ring.length; i++) {
    area += ring[i-1][0]*ring[i][1] - ring[i][0]*ring[i-1][1];
  }
  return Math.abs(area) >= 1e-15;
}

// Match the annotation service's WGS84 shape checks. Keep only the geometry:
// GeoJSON properties, labels and other private fields must never cross workspaces.
export function recordShape(input: unknown): Geometry | undefined {
  if (!input || typeof input !== "object") return;
  const {type,coordinates} = input as Record<string, unknown>;
  if (type === "Point" && validPosition(coordinates)) return {type,coordinates};
  if (type === "LineString" && validLine(coordinates)) return {type,coordinates};
  if (type === "Polygon" && Array.isArray(coordinates) && coordinates.length && coordinates.length <= 100 &&
    coordinates.every(validRing)) return {type,coordinates};
}
