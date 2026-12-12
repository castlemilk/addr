import type { Address } from "../geo-engine";
import type { MapCapture, Neighbourhood } from "../map-estimates/types";
import type { Site } from "../studio-site";
import type { PropertyMapping } from "../property-register";
import type { ScenePoint } from "../scene-types";
import type { Frontage } from "./street";

export const LAYERS = {
  overview: "Overview", street: "Nature strip", elevation:"Elevation", roofs: "Buildings", trees: "Trees",
  ground: "Ground", objects: "Objects", survey: "Tree survey",
};
export type Layer = keyof typeof LAYERS;
export type Group = Exclude<Layer,"overview"> | "lot";

export const METRICS = {
  strip: ["Nature strip area", "m²", "From the lot to the visible road edge, including any path and crossings. Only sides with image support contribute."],
  frontage: ["Street frontage", "m", "Total length of supported straight edges along named roads, including edges without a width."],
  width: ["Strip width", "m", "Estimated distance to the road edge. A corner uses a length-weighted mean of its measured sides."],
  remaining: ["Strip after paving", "m²", "Area after subtracting detected paths and crossings. Other paving and obstructions may remain."],
  green: ["Visible green on strip", "m²", "Green pixels on the remainder, including overhanging plants. This does not measure lawn area."],
  dark: ["Dark or obscured strip", "m²", "Dark image cells over the strip after subtracting detected paving. They can reflect shade, the surface itself or poor visibility."],
  streetTrees: ["Street tree points", "", "Historical Vicmap tree positions inside the estimated strip, regardless of ownership."],
  paths: ["Possible path area", "m²", "Area of visible parallel paving bands. Missing evidence does not rule out a path."],
  crossings: ["Possible crossings", "", "Continuous paved bands between the lot and the street. Only positive detections are listed."],
  planningOverlap: ["Flood planning overlap", "%", "Share of the mapped lot intersecting a checked Vicmap flood planning control. Overlap alone cannot establish flood risk."],
  grade: ["Land slope", "%", "Grade of a plane fitted to the mapped ground across a single lot. A 10% grade means a 1 m fall over 10 m horizontally."],
  relief: ["Elevation range", "m", "Difference between the highest and lowest estimated ground on the lot. Excludes buildings and trees."],
  elevation: ["Mean elevation", "m", "Average estimated ground level above Australian Height Datum (AHD), from historical Vicmap contours and spot heights."],
  lot: ["Site area", "m²", "Plan area within a single mapped property boundary, excluding holes and the street."],
  buildings: ["Building candidates", "", "Footprint candidates for a site with mapped building coverage. A footprint may serve several addresses."],
  built: ["Building coverage", "%", "Share of the site under supported building footprints. Overlaps count once."],
  aerialRoof: ["Registered aerial roof", "m²", "Original complete roof outline where the aerial and building records agree. A later correction can change the selected model."],
  savedRoof: ["Saved roof footprint", "m²", "Plan area in the saved roof file. The selected model can use a newer outline."],
  crowns: ["Crown centres", "", "Crown centres on the lot in a scan covering the full lot. They can differ from trunk positions."],
  canopy: ["Canopy cover", "%", "Combined crown area over the lot, including overhangs. Overlapping outlines count once. Full scans only."],
  survey: ["Survey points on lot", "", "Tree positions from the historical Vicmap survey. Some points have no height."],
  solar: ["Saved solar detections", "", "Positive solar detections from matched address analyses. An array may span multiple panels."],
  pool: ["Possible pool", "", "Addresses with a positive detection in a matched analysis. Check the photograph."],
} as const;
export type Metric = keyof typeof METRICS;
export type Metrics = Partial<Record<Metric,number>>;

export function byAddress(metric: Metric) {
  return ["savedRoof","aerialRoof","solar","pool"].includes(metric);
}

export const overlapBands = {
  none:"No overlap", partial:"Part of lot", full:"Whole lot",
};
export type Overlap = keyof typeof overlapBands | "any";
export function matchesOverlap(value:number, filter:Overlap) {
  if (filter==="any") return value>0;
  if (filter==="none") return value===0;
  if (filter==="full") return value===100;
  return value>0 && value<100;
}

export type Choice = { id: number; uuid: string; name: string };
export type AreaRow = Choice & { lat: number; lon: number; value: number | null; surface: number | null };
export type Area = {
  metric: Metric; suburb: string; suburbs: { name: string; count: number }[]; rows: AreaRow[];
  otherArea?: { suburb: "MOOROOLBARK" | "ALL"; count: number };
};
export type SurveyTree = { ufi: string; lon: number; lat: number; radius: number | null; height: number | null };
export type ModelTrial = { aerial?: number; geometry?: number; scaleOnly?: number; fallback?: string };
export type Study = { one: ModelTrial; nearby: ModelTrial };
export type Comparison = Study & { centre: { lon: number; lat: number }; radius: number; prior: number; image: string; signature: string };

export type Fact = { name: string; value: number | string; unit?: string };
export type Shape = ScenePoint[][];
export type Item = {
  key: string; group: Group; label: string; kind: string; source: string;
  rings: Shape; shape?: "line" | "point"; segments?: Shape;
  area?: number; height?: number; length?: number; width?: number; radius?: number;
  lotShare?: number; stripShare?: number; centred?: boolean;
  scene?: string; object?: string; photoHeight?: number;
  reference?: { ufi: string; height: number }; trial?: Study;
  notes?: string; facts?: Fact[];
};
export type PropertyData = {
  district?: PropertyMapping["district"];
  elevation?: PropertyMapping["elevation"];
  studio?: {site:Site; neighbourhood?:Neighbourhood};
  address: Address; other: Choice[]; pinCount: number; titles: string[]; status?: string;
  items: Item[]; photos: MapCapture[]; metrics: Metrics; warnings: string[];
  street: Frontage[]; canopy: PropertyMapping["canopy"]; sources: PropertyMapping["sources"];
  study: boolean; saved: Fact[];
};
