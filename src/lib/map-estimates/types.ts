import type { Geometry } from "geojson";
import type { AerialRoof, Deep3DBuildingData } from "../deep-3d-model";
import type { SceneKind, SceneModel, ScenePoint } from "../scene-types";
import { DEFAULT_SUN } from "../studio-site";

export type Origin = Deep3DBuildingData["centroid"];
export type AddressPin = Origin & { uuid?: string; name: string };
export type Footprint = { ring: ScenePoint[]; holes: ScenePoint[][] };
export type Evidence = { scene: string; id: string; reviewed: boolean };
export type MapRoof = Evidence & {
  kind: "building";
  building: Deep3DBuildingData;
  uncertain: boolean;
  defaultHeight?: boolean;
  /** Only an unambiguous register link can supersede a saved address roof. */
  match?: AddressPin & { id: number; mapped?: Geometry };
};
export type MapObject = Footprint & Evidence & {
  kind: Exclude<SceneKind, "building">;
  model: SceneModel;
  footprintOnly: boolean;
  /** An unreviewed patch beyond the footprint range for a single crown. */
  canopyPatch?: boolean;
  /** Qualifying historical observations inside a completely covered patch. */
  patchHeights?: { count: number; low: number; median: number; high: number };
  parent?: string;
  possibleFixture?: boolean;
  vicmap?: { ufi: string; height: number };
};

export type MapCapture = Pick<AerialRoof["photo"], "sha" | "provider" | "width" | "height" | "scene" | "pixelToMeters">;
export type SurveyMarker = { ufi: string; xy: ScenePoint; height: number; radius: number };
export type Neighbourhood = {
  /** All object XY and photo affines use these east/north local Mercator metres.
   * Roof surfaces keep their own centred Studio frames and precision. */
  origin: Origin;
  captures: MapCapture[];
  roofs: MapRoof[];
  objects: MapObject[];
  /** Historical points, independent of present-day masks and height matches. */
  survey?: SurveyMarker[];
  unavailable: number;
  limited: boolean;
};

export const DETAIL_ZOOM = 17;
export const DETAIL_RADIUS = 145;
export const VICMAP_TREES = "https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point";
export type MapKind = SceneKind | "roof_fixture" | "tree_survey";
export const OBJECT_TITLES: Record<MapKind, string> = {
  tree_survey: "Historical tree height", building: "Roof", tree: "Tree crown", vegetation: "Low vegetation", car: "Vehicle", road: "Road",
  driveway: "Driveway", footpath: "Footpath", solar_panel: "Solar array", chimney: "Chimney",
  skylight: "Skylight", pool: "Pool", water: "Water", other: "Object", roof_fixture: "Possible roof fixture",
};

export const DEFAULT_KINDS: MapKind[] = ["building", "tree", "solar_panel", "car", "pool", "water", "skylight", "chimney"];
export type LayerDisplay = {
  kinds: readonly MapKind[];
  edges: boolean;
  texture: boolean;
  treePhotos: boolean;
  historicalHeights: boolean;
  fadeForeground: boolean;
  canopyOpacity: number;
  sun: typeof DEFAULT_SUN;
  satelliteShadows: boolean;
};
export const DEFAULT_DISPLAY: LayerDisplay = {
  kinds: DEFAULT_KINDS, edges: true, texture: true, treePhotos: true, fadeForeground: true, canopyOpacity: 74,
  sun: DEFAULT_SUN, satelliteShadows: false, historicalHeights: false,
};
