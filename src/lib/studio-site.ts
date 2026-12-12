import type { FeatureCollection, Geometry, Position } from "geojson";
import type { AerialRoof, AerialWindow, Deep3DBuildingData, Deep3DTerrain } from "./deep-3d-model";
import { latLonToTile } from "./deep-3d-model";

export type Site = {
  lat: number;
  lon: number;
  title: string;
  building: Deep3DBuildingData | null;
  source: string;
  aerial?: AerialRoof;
  correction?: Deep3DBuildingData;
  mappedSupport?: { aerial: number; correction: number };
  notice?: string;
  outlines?: FeatureCollection;
  showCrowns?: boolean;
  elevation?: import("./elevation").SiteElevation;
  inspectPhoto?: boolean;
};

export const AERIAL_SIZE = 512;
export const GRID_SIZE = 128;
export const DEFAULT_RELIEF = 1 / 1.5;
export const DEFAULT_SUN = { azimuth: 42, elevation: 55, shadows: true };

/** Bearing is clockwise from geographic north. The renderer has east +X, up +Y, north -Z. */
export function sunDirection(azimuth: number, elevation: number): [number, number, number] {
  const bearing = azimuth * Math.PI / 180;
  const altitude = elevation * Math.PI / 180;
  const horizontal = Math.cos(altitude);
  return [horizontal * Math.sin(bearing), Math.sin(altitude), -horizontal * Math.cos(bearing)];
}

type Ring = [number, number][];

/** Convert each complete polygon, including its holes, to the roof's local metre frame. */
export function projectPolygons(geometry: Geometry, lon: number, lat: number): Ring[][] {
  const polygons = geometry.type === "Polygon" ? [geometry.coordinates]
    : geometry.type === "MultiPolygon" ? geometry.coordinates : [];
  const east = 111320 * Math.cos(lat * Math.PI / 180);
  function valid(ring: Position[]) {
    const first = ring[0], last = ring[ring.length - 1];
    return ring.length >= 4 && first[0] === last[0] && first[1] === last[1] &&
      ring.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y) && Math.abs(x) <= 180 && Math.abs(y) <= 90);
  }
  return polygons.filter(p => p.length && p.every(valid)).map(p => p.map(ring =>
    ring.slice(0, -1).map(([x, y]): [number, number] => [(x - lon) * east, (y - lat) * 111320])));
}

/** Keep one geographic scale for the centred texture, displacement, roof and parcel. */
export function studioFrame(site: Site) {
  const { building } = site;
  const { lat, lon } = building?.centroid ?? site;
  const span = building ? Math.max(building.widthMeters, building.depthMeters) : 0;
  const alternate = site.aerial && site.correction
    ? (building === site.aerial.building ? site.correction : site.aerial.building)
    : null;
  const comparison = alternate ? registeredRings(alternate, lon, lat) : [];
  const required = (comparison[0] ?? []).reduce((width, [x,y]) =>
    Math.max(width, 2.1 * Math.abs(x), 2.1 * Math.abs(y)), span * 1.8);
  const circumference = 40075016.686 * Math.cos(lat * Math.PI / 180);
  let zoom = 19;
  const widthAt = (level: number) => circumference * (AERIAL_SIZE / 256) / 2 ** level;
  while (zoom > 13 && widthAt(zoom) < required) zoom--;
  const width = widthAt(zoom);
  const project = (ring: Ring) => ring.map(([x, y]): [number, number] => [.5 + x / width, .5 - y / width]);
  const footprint = building ? {
    ring: project(building.ringMeters),
    holes: building.holesMeters?.map(project),
  } : undefined;
  const features = site.outlines?.features ?? [];
  const lots = features.filter(f => f.properties?.role === "property");
  // Prefer the matched roof's boundary. Only infer one from an unambiguous address lot.
  const mapped = lots.length === 1 ? projectPolygons(lots[0].geometry, lon, lat) : [];
  const parcel = building?.parcelRingMeters?.length ? [building.parcelRingMeters]
    : mapped.length === 1 ? mapped[0] : [];
  const crowns = features.filter(f => f.properties?.role === "canopy")
    .flatMap(f => projectPolygons(f.geometry, lon, lat))
    .filter(([ring]) => ring.some(([x, y]) => Math.abs(x) <= width / 2 && Math.abs(y) <= width / 2));
  const contours = (site.elevation?.contours ?? []).flatMap(c=>c.lines).map(line =>
    line.map(([x,y]):[number,number] => {
      const { dx,dy }=registration({lon:x,lat:y},lon,lat);
      return [dx,dy];
    }));
  const photo = site.aerial && registeredPhoto(site.aerial, lon, lat);
  return { lat, lon, width, zoom, span, footprint, scale: 32 / width, parcel, crowns, photo, comparison, contours };
}
export type StudioFrame = ReturnType<typeof studioFrame>;

/** Both roofs and crown tops sample the same north-up Studio canvas.
 * CanvasTexture flips the image vertically, so V increases towards north. */
export function studioUV(positions: ArrayLike<number>, width: number) {
  const uv = new Float32Array(positions.length / 3 * 2);
  for (let i = 0, j = 0; i < positions.length; i += 3) {
    uv[j++] = .5 + positions[i] / width;
    uv[j++] = .5 + positions[i+1] / width;
  }
  return uv;
}

/** A correction and a scan may have different origins. Put both drawings
 * and the photograph in the active model's local Mercator metre frame. */
export function registration(from: Deep3DBuildingData["centroid"], lon: number, lat: number) {
  const y = (value: number) => Math.asinh(Math.tan(value * Math.PI / 180));
  const metres = 40075016.686 * Math.cos(lat * Math.PI / 180);
  const scale = Math.cos(lat * Math.PI / 180) / Math.cos(from.lat * Math.PI / 180);
  return { scale, dx: (from.lon - lon) * metres / 360, dy: (y(from.lat) - y(lat)) * metres / (2 * Math.PI) };
}

export function registeredRings(building: Deep3DBuildingData, lon: number, lat: number) {
  const { scale, dx, dy } = registration(building.centroid, lon, lat);
  return [building.ringMeters, ...building.holesMeters ?? []].map(ring =>
    ring.map(([x, y]): [number, number] => [x * scale + dx, y * scale + dy]));
}

export function registeredPhoto({ building, photo }: AerialRoof, lon: number, lat: number) {
  const { scale, dx, dy } = registration(building.centroid, lon, lat);
  const matrix = photo.pixelToMeters.map(row => row.map(n => n * scale));
  matrix[2][0] += dx;
  matrix[2][1] += dy;
  return { ...photo, pixelToMeters: matrix };
}

/** Canvas affine for the original pixels, including rotation and north-up Y inversion. */
export function photoTransform(matrix: number[][], width: number, size: number) {
  const k = size / width;
  return [
    matrix[0][0] * k, -matrix[0][1] * k, matrix[1][0] * k, -matrix[1][1] * k,
    size / 2 + matrix[2][0] * k, size / 2 - matrix[2][1] * k,
  ] as const;
}

export async function loadCaptureBitmap(photo: AerialRoof["photo"], signal: AbortSignal) {
  const params = new URLSearchParams({ id: photo.scene, version: photo.sha });
  const response = await fetch(`/api/scenes/image?${params}`, { signal });
  if (!response.ok) return null;
  const blob = await response.blob();
  if (crypto.subtle) {
    const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
    if (Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, "0")).join("") !== photo.sha) return null;
  }
  const bitmap = await createImageBitmap(blob);
  if (signal.aborted || bitmap.width !== photo.width || bitmap.height !== photo.height) {
    bitmap.close();
    return null;
  }
  return bitmap;
}

export async function loadRoofPhoto(frame: StudioFrame, signal: AbortSignal): Promise<AerialWindow | null> {
  const photo = frame.photo;
  if (!photo) return null;
  const bitmap = await loadCaptureBitmap(photo, signal);
  if (!bitmap) return null;
  try {
    signal.throwIfAborted();
    const size = 1024;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    // Do not stitch a second flight or a different date into the source photograph.
    ctx.fillStyle = "#2a3d4d";
    ctx.fillRect(0, 0, size, size);
    ctx.setTransform(...photoTransform(photo.pixelToMeters, frame.width, size));
    ctx.drawImage(bitmap, 0, 0);
    ctx.resetTransform();
    return { canvas, loaded: 1, total: 1 };
  } finally {
    bitmap.close();
  }
}

/** The sidecar returns one XYZ tile plus its inference margin, not the centred imagery crop. */
export function depthWindow(frame: StudioFrame, terrain: Deep3DTerrain & { marginFraction?: number }) {
  const level = frame.zoom - 1;
  const { x, y } = latLonToTile(frame.lat, frame.lon, level);
  const n = 2 ** level;
  const rad = frame.lat * Math.PI / 180;
  const cx = (frame.lon + 180) * n / 360 - x;
  const cy = (1 - Math.asinh(Math.tan(rad)) / Math.PI) * n / 2 - y;
  // Older sidecars used the ImageryFetcher defaults (32 px around a 512 px tile).
  const margin = terrain.marginFraction ?? 32 / 512;
  const span = 1 / (1 + 2 * margin);
  return { ...terrain, window: { x: (cx - .5 + margin) * span, y: (cy - .5 + margin) * span, span } };
}

export async function fetchStudioDepth(frame: StudioFrame, signal: AbortSignal) {
  const { z, x, y } = latLonToTile(frame.lat, frame.lon, frame.zoom - 1);
  const response = await fetch(`/api/depth?z=${z}&x=${x}&y=${y}`, { signal });
  if (!response.ok) return null;
  const tile = await response.json();
  if (tile?.x !== x || tile.y !== y || tile.z !== z || !Number.isInteger(tile.size) || tile.size < 2 || tile.size > 512 ||
    !Array.isArray(tile.values) || tile.values.length !== tile.size ** 2 ||
    !tile.values.every((n: number) => Number.isFinite(n) && n >= 0 && n <= 1) ||
    (tile.marginFraction !== undefined && !(tile.marginFraction >= 0 && tile.marginFraction <= 1))) return null;
  return depthWindow(frame, tile);
}
