import catalog from "../../gen/property/v1/catalog.json";
import type { Polygon } from "geojson";
import type { Centre } from "../elevation";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { PlantingImpact, ProposedTree, ScenarioCanopy } from "../../gen/property/v1/scenarios_pb";

export const SCENARIOS = ["flood","heat","wind"] as const;
export type Scenario = typeof SCENARIOS[number];
export type TreeSettings={historicalHeights?:boolean;planting?:string};
export type TreeInput=Omit<PlainMessage<ProposedTree>,"cell">;
export type Canopy=Omit<PlainMessage<ScenarioCanopy>,"impact"> & {
  impact?:Omit<PlainMessage<PlantingImpact>,"retainedGrid"> & {retainedGrid:Grid};
};
export type Settings =
  | { scenario:"flood"; rise:number }
  | (TreeSettings & { scenario:"heat"; season:"summer"|"winter"; hour:number; trees:boolean })
  | (TreeSettings & { scenario:"wind"; bearing:number; trees:boolean });

export const examples = catalog.examples.map(e => ({ ...e, scenario: e.scenario as Scenario }));
export const defaults = Object.fromEntries(examples.map(e => [e.scenario, e.settings])) as {
  [S in Scenario]: Extract<Settings, { scenario: S }>;
};

export function scenarioLink({id,uuid}:{id:number;uuid?:string},scenario:Scenario) {
  const query=new URLSearchParams({address:String(id),view:"scenarios",scenario});
  if (uuid) query.set("addressUuid",uuid);
  return "/explore?"+query;
}

export function scenarioQuery(input:Settings) {
  const query=new URLSearchParams();
  if (input.scenario==="flood") query.set("rise",String(input.rise));
  else {
    query.set("trees",String(input.trees));
    if (input.historicalHeights) query.set("historicalHeights","true");
    if (input.planting) query.set("planting",input.planting);
    if (input.scenario==="heat") {
      query.set("hour",String(input.hour));
      query.set("season",input.season);
    } else query.set("bearing",String(input.bearing));
  }
  return query;
}

export type Control = {
  layer:"plan_overlay"|"plan_zone"; ufi:number; code:string; name:string; council:string;
  geometry:Polygon; areaM2:number;
};
export type Planning = {
  version:string; areaM2:number; percent:number; controls:Control[]; credit:string;
  sources:{ layer:Control["layer"]; url:string; retrieved:string; sha256:string }[];
};

export type Grid = {
  origin:Centre; west:number; north:number; cols:number; rows:number; step:number;
  unit:"m" | "%" | "h"; values:(number|null)[];
};
export type StudyResult = {
  grid:Grid; sampleAreaM2:number; assumptions:string[];
} & (
  { scenario:"flood"; levelAhd:number; wetM2:number; wetPercent:number; maxDepth:number } |
  { scenario:"heat"; sun:{azimuth:number; altitude:number}; meanDirectPercent:number;
    shadeM2:number; shadePercent:number; treeShadeM2:number } |
  { scenario:"wind"; openPercent:number; clearM2:number; treeScreenPoints:number; bearing:number }
);

export type ScenarioSeries = {
  axis:"rise"|"hour"|"bearing"; measure:"wetPercent"|"shadePercent"|"openPercent";
  points:{at:number;percent:number|null;withTrees?:number;withoutTrees?:number;retained?:number}[];
};
export type ShadeDuration = {
  addedShade:Grid; directSun:Grid; meanAddedHours:number; meanSunHours:number; threeHourM2:number; note:string;
  newShade?:Grid; meanNewHours?:number; oneHourNewM2?:number;
};
export type ScenarioReport = {
  series?:ScenarioSeries;
  duration?:ShadeDuration;
  canopy?:Canopy;
  uuid:string; input:Settings; result:StudyResult|null; planning:Planning|null;
  unavailable?:string;
  evidence:{ terrain:string|null; terrainSource:string; terrainNote:string;
    roofs:number|null; crowns:number|null; missingCrowns:number|null; radius:number; warnings:string[] };
};
