import { mapTiles } from "./map-tiles";

/** A centred aerial surface. The building itself comes from the shared roof geometry. */
export interface Deep3DFootprint {
  /** Building ring in normalized image UV coordinates ([0..1] u right, v down). */
  ring: [number, number][];
  holes?: [number, number][][];
}

export interface Deep3DRooflinePart {
  /** Part ring in metres relative to the building centroid (x east, y north). */
  ring: [number, number][];
  /** Per-ring-vertex roof height in metres. */
  z: number[];
}

/** The original roof image in the exact same local frame as the mesh. */
export interface RoofPhoto {
  scene: string;
  sha: string;
  width: number;
  height: number;
  provider: "google" | "esri" | "apple" | "unknown";
  pixelToMeters: number[][];
}

export interface AerialRoof {
  addressId: number;
  addressUuid?: string;
  objectId: string;
  revision: number;
  signature: string;
  photo: RoofPhoto;
  source: "detection" | "edited" | "reviewed";
  uncertain: boolean;
  fitted: boolean;
  reconciledSeam?: boolean;
  heightSource: string;
  building: Deep3DBuildingData;
}

export interface Deep3DBuildingData {
  height: number;
  eaveHeight: number;
  ridgeHeight: number;
  roofType: "flat" | "hipped" | "gabled" | "mixed";
  ridgeAngle: number | null;
  areaM2: number;
  levels: number | null;
  kind: string | null;
  centroid: { lat: number; lon: number };
  /** Exterior ring in metres relative to the centroid (x east, y north). */
  ringMeters: [number, number][];
  holesMeters?: [number, number][][];
  widthMeters: number;
  depthMeters: number;
  /** Roof surface material from a CRM correction (e.g. "terracotta"). */
  roofMaterial?: string | null;
  /** Per-plane roofline partition (TU Delft port); preferred over roofType. */
  rooflineParts?: Deep3DRooflinePart[] | null;
  /** Property / parcel boundary ring in metres relative to centroid. */
  parcelRingMeters?: [number, number][] | null;
}

export interface Deep3DModelInput {
  imageSource: HTMLCanvasElement | null;
  vegetation?: boolean;
  resolution?: number; // Grid resolution (default 128x128)
  /** Ground in metres, independently mapped, with an absolute vertical datum. */
  ground?: import("./studio-terrain").StudioGround | null;
  /** Relative visual relief from a depth tile, including buildings and trees. */
  terrain?: Deep3DTerrain | null;
  /** Vertical metres spanned by the full terrain relief range. */
  terrainReliefMeters?: number;
  /** Real roof outline (from AI tile pipeline); drives the heightfield shape. */
  footprint?: Deep3DFootprint;
}

export interface Deep3DTerrain {
  size: number;
  /** Row-major relative relief 0..1 over one padded tile. */
  values: number[];
  /** UV origin of the centred crop and the width of that crop in depth-tile units. */
  window?: { x: number; y: number; span: number };
}

export interface Deep3DModelOutput {
  resolution: number;
  heightfield: Float32Array; // Heights in meters for each vertex (resolution * resolution)
  maxHeight: number;
  datum?: number;
  heatmap: HTMLCanvasElement;
  metrics: {
    /** Local reference for a level building on the variable ground. */
    groundHeightMeters: number;
    /** Ground relief across the footprint (max - min, metres). */
    groundReliefMeters: number;
  };
}

function pointInRing(x: number, y: number, ring: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i];
    const b = ring[j];
    if (
      a[1] > y !== b[1] > y &&
      x < ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1] || 1e-9) + a[0]
    ) {
      inside = !inside;
    }
  }
  return inside;
}

/** Combine optional estimates only. The shared mesh owns the roof geometry and dimensions. */
export async function generateDeep3DHeightmap(
  input: Deep3DModelInput
): Promise<Deep3DModelOutput> {
  const res = input.resolution ?? 128;
  const numVertices = res * res;
  const heightfield = new Float32Array(numVertices);

  // Downsample for the relief grid only. Preserve the original texture for the viewport.
  if (typeof document === "undefined") {
    throw new Error("generateDeep3DHeightmap requires a DOM canvas");
  }
  const canvas = document.createElement("canvas");
  canvas.width = res;
  canvas.height = res;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Could not create 2D canvas context");

  let data: Uint8ClampedArray | undefined;
  if (input.imageSource && input.vegetation) {
    ctx.drawImage(input.imageSource, 0, 0, res, res);
    data = ctx.getImageData(0, 0, res, res).data;
  }
  // Both the footprint and the displacement samples are in the centred aerial window's UV frame.
  const footprintRing = input.footprint?.ring;
  // Terrain relief from the ML depth model: bilinear sample in tile UV, scaled
  // to metres by terrainReliefMeters. Ground, canopy, and the carved footprint
  // all sit on this surface so the studio models the property's gradient.
  const ground = input.ground;
  if (ground && ground.values.length!==numVertices) throw Error("Ground grid does not match the view.");
  const terrain = ground ? null : input.terrain ?? null;
  const terrainRelief = Math.max(1, input.terrainReliefMeters ?? 8);
  // Terrain is the low-frequency component of the depth field: blur out roofs
  // and canopies so the ground models the property's slope, not obstacles.
  const terrainGrid = (() => {
    if (!terrain || terrain.values.length === 0) return null;
    const size = terrain.size;
    const radius = 5;
    const out = new Float32Array(size * size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        let sum = 0;
        let count = 0;
        for (let dy = -radius; dy <= radius; dy++) {
          const yy = Math.min(size - 1, Math.max(0, y + dy));
          for (let dx = -radius; dx <= radius; dx++) {
            const xx = Math.min(size - 1, Math.max(0, x + dx));
            sum += terrain.values[yy * size + xx] ?? 0;
            count++;
          }
        }
        out[y * size + x] = sum / count;
      }
    }
    return { size, values: out };
  })();
  const sampleTerrain = (u: number, v: number): number => {
    if (!terrainGrid || terrainGrid.values.length === 0) return 0;
    const size = terrainGrid.size;
    // The aerial mosaic is centred on the building, while the depth grid covers one padded XYZ tile.
    if (terrain?.window) {
      u = terrain.window.x + u * terrain.window.span;
      v = terrain.window.y + v * terrain.window.span;
    }
    const fx = Math.min(1, Math.max(0, u)) * (size - 1);
    const fy = Math.min(1, Math.max(0, v)) * (size - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(size - 1, x0 + 1);
    const y1 = Math.min(size - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const v00 = terrainGrid.values[y0 * size + x0] ?? 0;
    const v10 = terrainGrid.values[y0 * size + x1] ?? 0;
    const v01 = terrainGrid.values[y1 * size + x0] ?? 0;
    const v11 = terrainGrid.values[y1 * size + x1] ?? 0;
    const top = v00 * (1 - tx) + v10 * tx;
    const bottom = v01 * (1 - tx) + v11 * tx;
    return (top * (1 - ty) + bottom * ty) * terrainRelief;
  };
  const ringPoints = footprintRing?.length ? footprintRing : [[.5, .5]];
  const ringTerrain = ringPoints.map(([u, v]) => sampleTerrain(u, v));
  const groundHeightMeters = ground?.base ?? (terrain ? Math.min(...ringTerrain) : 0);
  const groundReliefMeters = ground?.variation ?? (terrain
    ? Math.max(...ringTerrain) - Math.min(...ringTerrain)
    : 0);

  let maxH = 0;
  for (let y = 0; y < res; y++) {
    const v = y / (res - 1);
    for (let x = 0; x < res; x++) {
      const u = x / (res - 1);
      const index = y * res + x;
      let height = ground?.values[index] ?? sampleTerrain(u, v);
      if (footprintRing && pointInRing(u, v, footprintRing) &&
          !input.footprint?.holes?.some(hole => pointInRing(u, v, hole))) {
        // Image depth can include a second roof. True ground remains continuous.
        if (!ground) height = groundHeightMeters + .12;
      } else if (data && footprintRing) {
        const pixel = index * 4;
        const r = data[pixel], g = data[pixel + 1], b = data[pixel + 2];
        const excessGreen = (2 * g - r - b) / (r + g + b + 1);
        if (excessGreen > .05 && g > 55) {
          // A colour heuristic for display. No derived height is written to the register.
          height += excessGreen > .2 && g < 165
            ? 2.2 + Math.min(4.5, (excessGreen - .2) * 30)
            : .35 + excessGreen * 1.2;
        }
      }
      heightfield[index] = height;
      maxH = Math.max(maxH, height);
    }
  }

  // Keep the colour scale identical to the Studio legend, even on a flat surface.
  const heat = ctx.createImageData(res, res);
  for (let i = 0; i < numVertices; i++) {
    const fraction = heightfield[i] / Math.max(1, maxH) * (RELIEF_COLOURS.length - 1);
    const stop = Math.min(Math.floor(fraction), RELIEF_COLOURS.length - 2);
    const weight = fraction - stop;
    for (let channel = 0; channel < 3; channel++) {
      heat.data[i * 4 + channel] = (1 - weight) * RELIEF_COLOURS[stop][channel] + weight * RELIEF_COLOURS[stop + 1][channel];
    }
    heat.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(heat, 0, 0);
  return {
    resolution: res, heightfield, maxHeight: maxH, heatmap: canvas, datum:ground?.datum,
    metrics: { groundHeightMeters, groundReliefMeters },
  };
}

/** Low to high. Each step is lighter than the last, so height reads without telling the hues apart. */
export const RELIEF_COLOURS = [[28, 26, 69], [66, 58, 142], [143, 74, 140], [226, 105, 74], [255, 180, 50], [255, 240, 170]];

/**
 * Converts Geographic Coordinates (Lat/Lon) to Slippy Map Tile Coordinates at a given zoom level.
 */
export function latLonToTile(
  lat: number,
  lon: number,
  zoom = 18
): { x: number; y: number; z: number } {
  const n = Math.pow(2, zoom);
  const x = Math.floor(((lon + 180) / 360) * n);
  const latRad = (lat * Math.PI) / 180;
  const y = Math.floor(
    ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n
  );
  return { x, y, z: zoom };
}

export interface AerialWindow {
  canvas: HTMLCanvasElement;
  loaded: number;
  total: number;
}

/** Blank tiles stay neutral. A missing tile must never look like a roof or a canopy. */
export async function loadCenteredSatelliteCanvas(
  lat: number,
  lon: number,
  vintage = "google-latest",
  zoom = 18,
  canvasSize = 512,
  signal?: AbortSignal
): Promise<AerialWindow> {
  const canvas = document.createElement("canvas");
  canvas.width = canvasSize;
  canvas.height = canvasSize;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Could not create aerial imagery canvas");

  ctx.fillStyle = "#3d4554";
  ctx.fillRect(0, 0, canvasSize, canvasSize);

  const n = Math.pow(2, zoom);
  const xPixel = ((lon + 180) / 360) * n * 256;
  const latRad = (lat * Math.PI) / 180;
  const yPixel =
    ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) *
    n *
    256;

  const half = canvasSize / 2;
  const xMin = xPixel - half;
  const xMax = xPixel + half;
  const yMin = yPixel - half;
  const yMax = yPixel + half;

  const txMin = Math.floor(xMin / 256);
  const txMax = Math.ceil(xMax / 256) - 1;
  const tyMin = Math.floor(yMin / 256);
  const tyMax = Math.ceil(yMax / 256) - 1;

  const tilePromises: Promise<void>[] = [];
  let loaded = 0;

  for (let tx = txMin; tx <= txMax; tx++) {
    for (let ty = tyMin; ty <= tyMax; ty++) {
      let tileUrl = "";
      if (vintage === "esri-recent") {
        tileUrl = `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${zoom}/${ty}/${tx}`;
      } else if (vintage === "esri-wayback") {
        tileUrl = `https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/23001/${zoom}/${ty}/${tx}`;
      } else {
        tileUrl = `https://mt1.google.com/vt/lyrs=${vintage === "google-hybrid" ? "y" : "s"}&x=${tx}&y=${ty}&z=${zoom}`;
      }

      const p = new Promise<void>((resolve) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        const finish = () => {
          clearTimeout(timer);
          signal?.removeEventListener("abort", finish);
          img.onload = img.onerror = null;
          if (!img.complete) img.removeAttribute("src");
          resolve();
        };
        const timer = setTimeout(finish, 5000);
        img.onload = () => {
          const dx = Math.round(tx * 256 - xMin);
          const dy = Math.round(ty * 256 - yMin);
          ctx.drawImage(img, dx, dy, 256, 256);
          loaded++;
          finish();
        };
        img.onerror = finish;
        signal?.addEventListener("abort", finish, { once: true });
        if (signal?.aborted) finish();
        else img.src = mapTiles(tileUrl);
      });
      tilePromises.push(p);
    }
  }

  await Promise.all(tilePromises);
  signal?.throwIfAborted();
  return { canvas, loaded, total: tilePromises.length };
}
