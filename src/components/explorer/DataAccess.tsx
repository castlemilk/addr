import { useState } from "react";
import { ArrowUpRight, Check, CodeXml, Copy } from "lucide-react";
import LayerPages, { type LayerCursor } from "./LayerPages";
import catalog from "@/gen/property/v1/catalog.json";
import { layers, propertyOperation, propertyPath, type PropertyOperation } from "@/lib/property-links";
import type { WindSelection } from "@/lib/scenarios/wind-view";
import type { GroundQuery } from "@/lib/ground/types";
import type { RainQuery } from "@/lib/design/rainfall";
import type { DesignQuery } from "@/lib/design/types";
import { scenarioQuery, type Settings, type TreeInput } from "@/lib/scenarios/types";

const methods = ["HTTP", "Connect", "MCP"] as const;
const copyLabels = { HTTP: "Copy URL", Connect: "Copy command", MCP: "Copy tool call" };

type Choice = {
  id: string;
  label: string;
  operation: PropertyOperation;
  tool: string;
  layer?: string;
  query?: { scope: "lot" } | { includeSun: true } | { includeHistory: true } | Omit<DesignQuery,"key"> | Omit<RainQuery,"key"> | WindSelection | Omit<GroundQuery,"key">;
};

const choices: Choice[] = [
  { id: "property", label: "Property summary", operation: "property", tool: "get_property" },
  { id: "propertyRecord", label: "Property record & shared checks", operation:"propertyRecord", tool:"get_property_record" },
  { id: "history", label: "Photo history · review flags", operation:"property", tool:"get_property", query:{includeHistory:true} },
  { id: "assessment", label: "Site & flood evidence", operation: "assessment", tool: "get_site_assessment" },
  { id: "design", label: "Site design & rainfall", operation: "design", tool: "get_site_design" },
  { id: "stationWind", label: "Station wind observations", operation: "stationWind", tool: "get_station_wind" },
  { id: "rainfall", label: "Recorded rain and creek levels", operation: "rainfall", tool: "get_rainfall" },
  { id: "model", label: "3D building mesh", operation: "model", tool: "get_property_model" },
  { id: "rain", label: "Roof rainfall · 10 mm", operation: "model", tool: "get_property_model", query: { rainMm: 10 } },
  { id: "sunlight", label: "Sunlight by roof facet", operation: "model", tool: "get_property_model", query: { includeSun: true } },
  { id: "lot", label: "Ground inside the lot", operation: "terrain", tool: "get_property_terrain", query: { scope: "lot" } },
  { id: "groundSection", label: "Street section & runoff", operation: "groundSection", tool: "get_ground_section" },
  { id: "terrain", label: "Ground and surroundings", operation: "terrain", tool: "get_property_terrain" },
  ...Object.entries(layers).map(([layer, label]) => ({
    id: "layer/" + layer, label, operation: "layer" as const, tool: "get_property_layer", layer,
  })),
];

function quote(value: string) {
  return "'" + value.replaceAll("'", "'\\''") + "'";
}

/** The app supplies the origin. A copied command never includes credentials or a query-supplied server. */
export default function DataAccess({ uuid, input, grids, design, history, rainfall, wind, roofUuid, ground }: {
  ground?:Omit<GroundQuery,"key">;
  wind?:WindSelection; uuid: string; roofUuid?:string; input?: Settings; grids?: boolean; history?:boolean; rainfall?:Omit<RainQuery,"key">; design?: Omit<DesignQuery,"key">;
}) {
  const [origin, setOrigin] = useState("");
  const [mode, setMode] = useState<typeof methods[number]>("HTTP");
  const [choice, setChoice] = useState(ground ? "groundSection" : input ? "scenario" : rainfall ? "rainfall" : design ? "design" : history ? "history" : "property");
  const [copied, setCopied] = useState("");
  const [cursor,setCursor] = useState<LayerCursor>();
  const goToPage = (next?:LayerCursor) => { setCopied(""); setCursor(next); };
  const options: Choice[] = ground ? choices.map(o=>o.id==="groundSection" ? {...o,query:ground} : o) : input ? [
    { id: "scenario", label: "Current scenario", operation: input.scenario, tool: "explore_property_scenario" },
    ...choices,
  ] : design?.waterContext==="hydro" ? choices.map(o=>o.id==="design" ?
    {...o,query:design,label:"Vicmap Hydro"} : o) : design ? choices.flatMap(o=>o.id==="design" ? [
    {...o,query:design,label:design.waterContext ? "Drainage map" : "Current site design"},
    design.waterContext ? {...o,id:"catchments",query:{...design,waterContext:"summary"},label:"Drainage summary"} :
      {...o,id:"cells",query:{...design,includeCells:true},label:"Design cells · runoff and shade"},
  ] : [o]) : choices;
  const recorded=design?.rainRecord;
  const selected = options.find(o => o.id === choice) ?? options[0];
  const current = selected.id==="stationWind" && wind ? {...selected,query:wind}
    : selected.id==="rainfall" && rainfall ? {...selected,query:rainfall}
    : selected.id==="rain" && recorded ? {...selected,query:{rainRecord:recorded}} : selected;
  const settings = current.id === "scenario" ? input : undefined;
  const key = current.operation==="model" && roofUuid ? roofUuid : uuid;
  const path = propertyPath(current.operation,key,current.layer);
  const page = current.layer && cursor?.path===path ? {offset:cursor.offset,layerVersion:cursor.layerVersion} : undefined;
  const args = {
    key,
    ...page,
    ...(settings && { ...settings, series: true }),
    ...(current.layer && { layer: current.layer }),
    ...current.query,
  };
  const { procedure, parameters } = propertyOperation(current.operation);
  // MCP uses one scenario tool. Each Connect method takes only its declared fields.
  const fields = Object.entries(args).filter(([name]) => parameters.some(p => p.name === name));
  const params = settings ? scenarioQuery(settings) : new URLSearchParams();
  if (settings) params.set("series", "true");
  for (const [key, value] of Object.entries(page ?? current.query ?? {})) params.set(key, String(value));
  const request = path + (params.size ? "?" + params : "");
  const url = origin + request;
  const toolArgs = Object.fromEntries(Object.entries(args).map(([k,v]) => [
    k.replace(/[A-Z]/g,c=>"_"+c.toLowerCase()), (k==="polygon" || k==="surfacePolygon") && typeof v==="string" ? JSON.parse(v) : v,
  ]));
  if (settings && settings.scenario!=="flood" && settings.planting) {
    toolArgs.planting=JSON.parse(settings.planting).map(({lon,lat,heightM,diameterM,baseM}:TreeInput)=>
      ({lon,lat,height_m:heightM,diameter_m:diameterM,base_m:baseM}));
  }
  if (settings && grids) toolArgs.include_grid = true;
  const snippet = {
    HTTP: url,
    MCP: JSON.stringify({ name: current.tool, arguments: toolArgs }, null, 2),
    Connect: [
      "curl -fsS " + quote(origin + procedure),
      "  -H 'Content-Type: application/json'",
      "  -H 'Connect-Protocol-Version: 1'",
      "  --data " + quote(JSON.stringify(Object.fromEntries(fields))),
    ].join(" \\\n"),
  }[mode];
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(snippet);
      setCopied("Copied");
    } catch {
      setCopied("Select text to copy");
    }
    setTimeout(() => setCopied(""), 2200);
  };
  return <details className="ex-access" onToggle={e => {
    setOrigin(e.currentTarget.open ? window.location.origin : "");
    if (!e.currentTarget.open) goToPage();
  }}>
    <summary>Use this data via API or MCP</summary>
    <div>
      <div className="ex-connections">
        <div className="ex-switch" role="group" aria-label="Data access method">
          {methods.map(m => <button type="button" key={m} aria-pressed={m === mode}
            onClick={() => { setCopied(""); setMode(m); }}>{m}</button>)}
        </div>
        <select aria-label="Property data" value={current.id} onChange={e => { goToPage(); setChoice(e.target.value); }}>
          {options.filter(o=>!o.layer).map(o => <option key={o.id} value={o.id}>{o.id==="rain" && recorded ? "Roof rainfall · current reading" :
            o.id==="design" && rainfall && !recorded ? "Site design · manual defaults" : o.label}</option>)}
          <optgroup label="GeoJSON layers">
            {options.filter(o=>o.layer).map(o=><option key={o.id} value={o.id}>{o.label}</option>)}
          </optgroup>
        </select>
        <button type="button" className="ex-text ex-access-copy" onClick={copy}
          aria-label={copied || copyLabels[mode]} title={copied || copyLabels[mode]}>
          {copied==="Copied" ? <Check size={17}/> : <Copy size={16}/>}
          <span aria-live="polite">{copied || copyLabels[mode]}</span>
        </button>
      </div>
      {copied==="Select text to copy" && <p role="status">Select the text below to copy it manually.</p>}
      {origin && current.layer && <LayerPages key={path} path={path} request={request} go={goToPage}/>}
      <pre className={mode==="HTTP" ? "ex-url" : undefined}><code>{snippet}</code></pre>
      <p>{mode === "MCP" ? `Use these tools/call parameters with the local ${catalog.mcp.server} or addr-review server. ` :
        mode === "Connect" ? "Run this curl command to call the Connect service with JSON. " :
        "Send a GET request. GeoJSON uses WGS84 coordinates. "}
        {current.layer ? "This request reads one page. Download the full GeoJSON for every feature." :
          "Availability depends on the local register. Missing evidence stays unknown."}</p>
      <div className="ex-connections">
        <a href={url} target="_blank" rel="noreferrer"><CodeXml size={16}/>{current.layer ? "Open page JSON" : "Open JSON"}</a>
        <a href={propertyOperation("catalog").path} target="_blank" rel="noreferrer">API catalogue <ArrowUpRight size={14}/></a>
        <a href={catalog.openapi} target="_blank" rel="noreferrer">OpenAPI <ArrowUpRight size={14}/></a>
        <a href={catalog.mcp.guide} target="_blank" rel="noreferrer">Setup guide <ArrowUpRight size={14}/></a>
      </div>
    </div>
  </details>;
}
