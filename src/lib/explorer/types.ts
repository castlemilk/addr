import type { PlainMessage } from "@bufbuild/protobuf";
import type { PropertyMetrics } from "../../gen/property/v1/evidence_pb";
import catalog from "../../gen/property/v1/catalog.json";
import type { Address } from "../geo-engine";
import type { MapCapture, Neighbourhood } from "../map-estimates/types";
import type { Site } from "../studio-site";
import type { PropertyMapping } from "../property-register";
import type { ScenePoint } from "../scene-types";
import type { Frontage } from "./street";

const { street, elevation, roofs, trees, ground, objects, survey } = catalog.layers;
export const LAYERS = { overview: "Overview", street, elevation, roofs, trees, ground, objects, survey };
export type Layer = keyof typeof LAYERS;
export type Group = Exclude<Layer,"overview"> | "lot";

export type Metric = keyof PlainMessage<PropertyMetrics>;
export type Metrics = Partial<Record<Metric,number>>;

export const METRICS = Object.fromEntries(catalog.metrics.map(({ metric, label, unit, meaning }) =>
  [metric, [label, unit, meaning] as const])) as Record<Metric, readonly [string, string, string]>;

const addressMetrics = new Set(catalog.metrics.filter(m => !m.siteGrouping).map(m => m.metric));
export function byAddress(metric: Metric) {
  return addressMetrics.has(metric);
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
export type AreaRow = Choice & { lat: number; lon: number; value: number | null; surface: number | null; siteGroup?:string; status?:string };
export type Area = {
  metric: Metric; suburb: string; suburbs: { name: string; count: number }[]; rows: AreaRow[];
  otherArea?: { suburb: "MOOROOLBARK" | "ALL"; count: number };
};
export type SurveyTree = { ufi: string; lon: number; lat: number; radius: number | null; height: number | null };
export type ModelTrial = { aerial?: number; geometry?: number; scaleOnly?: number; fallback?: string };
export type Study = { one: ModelTrial; nearby: ModelTrial };
export type Comparison = Study & { centre: { lon: number; lat: number }; radius: number; prior: number; image: string; signature: string };

export type Fact = { name: string; value: number | string; unit?: string; recordKey?: string };
export type SavedFact = Fact & { recordKey:string };
export type Shape = ScenePoint[][];
export type Item = {
  key: string; recordPrefix?: string; group: Group; label: string; kind: string; source: string;
  rings: Shape; shape?: "line" | "point"; segments?: Shape;
  area?: number; height?: number; length?: number; width?: number; radius?: number;
  lotShare?: number; stripShare?: number; centred?: boolean;
  scene?: string; object?: string; photoHeight?: number;
  reference?: { ufi: string; height: number }; trial?: Study;
  notes?: string; facts?: Fact[];
};
export type PropertyData = {
  locality?:Pick<import("../suburbs/types").Suburb,"salCode"|"state"|"slug"|"name">;
  applied?: import("../records/types").Applied[];
  district?: PropertyMapping["district"];
  elevation?: PropertyMapping["elevation"];
  surveyMarks?: PropertyMapping["surveyMarks"];
  pinCheck?: PropertyMapping["pinCheck"];
  serviceAreas?: import("../service-areas").AreaSummary;
  stormwater?: import("../stormwater").CityDrains;
  surroundings?: import("../surroundings").ContextSummary;
  studio?: {site:Site; neighbourhood?:Neighbourhood};
  address: Address; other: Choice[]; pinCount: number; titles: string[]; status?: string;
  items: Item[]; photos: MapCapture[]; metrics: Metrics; warnings: string[];
  street: Frontage[]; canopy: PropertyMapping["canopy"]; sources: PropertyMapping["sources"];
  study: boolean; saved: SavedFact[];
};
