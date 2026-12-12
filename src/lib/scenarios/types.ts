import type { Polygon } from "geojson";
import type { Centre } from "../elevation";

export const SCENARIOS = ["flood","heat","wind"] as const;
export type Scenario = typeof SCENARIOS[number];
export type Settings =
  | { scenario:"flood"; rise:number }
  | { scenario:"heat"; season:"summer"|"winter"; hour:number; trees:boolean }
  | { scenario:"wind"; bearing:number; trees:boolean };

export const defaults = {
  flood:{scenario:"flood",rise:.5},
  heat:{scenario:"heat",season:"summer",hour:15,trees:true},
  wind:{scenario:"wind",bearing:315,trees:true},
} satisfies Record<Scenario,Settings>;

export const examples = [
  { scenario:"flood", id:29676, uuid:"c4fd2bc1-740a-41cd-98a9-71cb846e561c",
    label:"7 Hyde Park Walk", title:"Where would water reach?", detail:"Compare the low ground with a mapped flood overlay." },
  { scenario:"heat", id:30288, uuid:"976f665f-0322-468d-b136-e29b4643b951",
    label:"16 Cambridge Road", title:"How much shade do trees add?", detail:"Follow the sun through a garden with dense canopy." },
  { scenario:"wind", id:28756, uuid:"2d0850bc-1aa4-47b9-b7cf-c748f395bbc7",
    label:"28 Central Avenue", title:"Which side is sheltered?", detail:"Change the wind direction on a steep block." },
] as const;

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
  unit:"m" | "%"; values:(number|null)[];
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
  points:{at:number;percent:number|null}[];
};
export type ScenarioReport = {
  series?:ScenarioSeries;
  uuid:string; input:Settings; result:StudyResult|null; planning:Planning|null;
  unavailable?:string;
  evidence:{ terrain:string|null; terrainSource:string; terrainNote:string;
    roofs:number|null; crowns:number|null; missingCrowns:number|null; radius:number; warnings:string[] };
};
