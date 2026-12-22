"use client";

import { Box, CarFront, Droplets, EyeOff, House, Leaf, LoaderCircle, RotateCcw, Sun, Trees, Waves, MapPin } from "lucide-react";
import { CLASS_NAMES } from "@/lib/scene-types";
import { DEFAULT_DISPLAY, DEFAULT_KINDS, DETAIL_RADIUS, type MapKind } from "@/lib/map-estimates/types";
import { TreeHeights } from "./TreeHeights";
import type { MeshStatus } from "@/lib/real-roof-layer";
import type { SelectedRoof } from "@/lib/property-roof";
import type { useMapDisplay, useNeighbourhood } from "./useNeighbourhood";

type Controls = ReturnType<typeof useMapDisplay>;
const secondary = (k: MapKind) => k !== "tree" && k !== "building" && k !== "tree_survey";
const order: MapKind[] = ["building", "tree", "tree_survey", "solar_panel", "car", "pool", "water", "vegetation",
  "driveway", "footpath", "road", "roof_fixture", "skylight", "chimney", "other"];
const names = { ...CLASS_NAMES, building: "Roofs & buildings", tree: "Tree crowns", tree_survey: "Historical tree heights", vegetation: "Low vegetation", roof_fixture: "Roof fixtures" };

export function QuickModels({ display, toggle, update, busy, counts, overview }: Controls & {
  busy: boolean; counts?: MeshStatus["counts"]; overview: boolean;
}) {
  const other = display.kinds.filter(secondary);
  const available = (kind: MapKind) => !counts || !!counts[kind];
  const activeObjects = other.some(available);
  const survey = display.kinds.includes("tree_survey");
  const message = overview ? "Zoom in for LiDAR" : !busy && !counts?.tree_survey ? "LiDAR heights unavailable" : undefined;
  function toggleObjects() {
    const previous = display.paused ?? DEFAULT_KINDS.filter(secondary);
    const restore = previous.some(available) ? previous : order.filter(k => secondary(k) && available(k));
    update({ kinds: [...display.kinds.filter(k => !secondary(k)), ...(activeObjects ? [] : restore)],
      paused: activeObjects ? other : undefined });
  }
  return <div className="model-dock" role="group" aria-label="3D map layers" aria-busy={busy}>
    {busy && <span role="status"><LoaderCircle size={14} aria-hidden/><span className="sr-only">Loading nearby models</span></span>}
    {(["building", "tree", "objects"] as const).map(kind => {
      const active = kind === "objects" ? activeObjects : display.kinds.includes(kind);
      const Icon = !active ? EyeOff : kind === "building" ? House : kind === "tree" ? Trees : Box;
      return <button type="button" key={kind} aria-pressed={active} data-kind={kind}
        disabled={kind === "objects" && !order.some(k => secondary(k) && available(k))}
        onClick={() => kind === "objects" ? toggleObjects() : toggle(kind)}>
        <Icon size={16} aria-hidden/>{kind === "building" ? "Roofs" : kind === "tree" ? "Trees" : "Objects"}
      </button>;
    })}
    {(!!counts?.tree_survey || survey) && <button type="button" data-kind="tree_survey"
      aria-pressed={survey} aria-label="Historical tree height markers"
      title={message ?? "2017–18 LiDAR heights at 2019 tree positions"}
      onClick={() => toggle("tree_survey")}>
      <MapPin size={16} aria-hidden/>LiDAR<span>2017–18</span>
    </button>}
    {survey && message && <p className="survey-status" role="status">{message}</p>}
  </div>;
}

export function ModelLayers({ display, toggle, update, area, status, busy, selected, onSource, satellite, terrain }: Controls & {
  area: ReturnType<typeof useNeighbourhood>;
  selected?: SelectedRoof | null;
  onSource: (value: "aerial" | "correction") => void;
  status?: MeshStatus;
  busy: boolean;
  satellite: boolean;
  terrain: boolean;
}) {
  const unavailable = area.phase === "error" || status?.failed;
  const detailed = (!!area.data?.captures.length || !!area.data?.survey?.length) && !status?.failed;
  const empty = area.phase === "ready" && !detailed;
  const counts = detailed && status?.data === area.data ? status.counts : undefined;
  const icons = { building: House, tree: Trees, tree_survey: MapPin, car: CarFront, solar_panel: Sun, vegetation: Leaf, water: Droplets, pool: Waves };
  const haveTrees = display.kinds.includes("tree");
  const matched = area.data?.objects.filter(o => o.vicmap).length ?? 0;
  const patches = area.data?.objects.filter(o => o.canopyPatch).length ?? 0;
  const showSurvey = display.kinds.includes("tree_survey");
  const haveRoofs = display.kinds.includes("building");
  const { sun } = display;
  const shadows = satellite ? display.satelliteShadows : sun.shadows;
  return <section className="model-settings" aria-label="3D estimates">
    <div className="model-heading">
      <h3>3D layers</h3>
      <button type="button" onClick={() => update({ kinds: order })}>All</button>
      <button type="button" onClick={() => update({ kinds: [] })}>None</button>
      <button type="button" onClick={() => update(DEFAULT_DISPLAY)}><RotateCcw size={12} aria-hidden/>Reset</button>
    </div>
    <p role="status" className="model-summary">
      {unavailable ? <>Nearby models didn’t load. <button type="button" onClick={area.retry}>Retry</button></>
        : area.phase === "overview" ? "Zoom in for detailed roof and object estimates."
        : busy ? "Fitting nearby models to aerial outlines…"
        : empty ? "No registered scans here. Showing available map data."
        : <>Estimates within {DETAIL_RADIUS} m of the scan centre.{area.data?.limited && " Nearest objects shown."}
          {!!area.data?.unavailable && " Some scans are unavailable."}</>}
    </p>
    <div className="model-list">
      {order.map(kind => {
        if (!busy && !detailed && secondary(kind)) return null;
        const Icon = icons[kind as keyof typeof icons];
        const count = counts ? counts[kind] ?? 0 : undefined;
        if (!count && kind === "tree_survey" && !showSurvey) return null;
        if (!count && ["other", "skylight", "chimney", "roof_fixture"].includes(kind)) return null;
        return <label key={kind} data-kind={kind}>
          {Icon ? <Icon size={15} aria-hidden/> : <span aria-hidden className="model-swatch"/>}
          <span>{names[kind]}</span>
          {count != null && <span className="model-count">{count}</span>}
          <input type="checkbox" checked={display.kinds.includes(kind)} aria-label={names[kind]} onChange={() => toggle(kind)}/>
        </label>;
      })}
    </div>
    <p className="model-summary">Heights and shapes are estimates.{detailed && " Partial crowns and vehicles show only their visible outline."}</p>
    {selected?.aerial && selected.correction && <label className="model-source">Selected roof
      <select aria-label="Selected roof" value={selected.building === selected.aerial.building ? "aerial" : "correction"}
        onChange={e => onSource(e.target.value as "aerial" | "correction")}>
        <option value="aerial">{selected.aerial.source === "reviewed" ? "Reviewed outline" : "Aerial outline"}</option>
        <option value="correction">Saved correction</option>
      </select>
    </label>}
    {haveTrees && detailed && <label className="canopy-control">Crown opacity
      <input type="range" min={15} max={100} step={1} aria-label="Crown opacity" value={display.canopyOpacity}
        onChange={event => update({ canopyOpacity: Number(event.target.value) })}/>
      <span>{display.canopyOpacity}%</span>
    </label>}
    {haveTrees && detailed && haveRoofs && selected && <label className="model-option"><input type="checkbox" checked={display.fadeForeground}
      onChange={e => update({ fadeForeground: e.target.checked })}/>Fade trees in front of selected roof</label>}
    {haveTrees && !!patches && <p className="model-summary">
      {patches === 1 ? "One large canopy patch has" : patches+" large canopy patches have"} no single supported height. Only the outlines are shown.
    </p>}
    {showSurvey && !busy && !counts?.tree_survey && <p className="model-summary">No historical heights to display here.</p>}
    {detailed && <TreeHeights matched={haveTrees ? matched : 0} markers={showSurvey && !!counts?.tree_survey} checked={display.historicalHeights}
      onChange={historicalHeights => update({ historicalHeights })}/>}
    {haveRoofs && <label className="model-option"><input type="checkbox" checked={display.edges}
      onChange={e => update({ edges: e.target.checked })}/>Roof edges</label>}
    {haveRoofs && satellite && <label className="model-option"><input type="checkbox" checked={display.texture}
      onChange={e => update({ texture: e.target.checked })}/>Project source photos onto roofs</label>}
    {haveTrees && detailed && satellite && <label className="model-option"><input type="checkbox" checked={display.treePhotos}
      onChange={e => update({ treePhotos: e.target.checked })}/>Project source photos onto crowns</label>}
    {detailed && <div className="model-sun">
      <label className="model-option"><input type="checkbox" checked={shadows}
        onChange={() => update(satellite ? { satelliteShadows: !shadows } : { sun: { ...sun, shadows: !shadows } })}/>
        Simulate shadows</label>
      {shadows && <details>
        <summary>Sun angles · {sun.azimuth}° / {sun.elevation}°</summary>
        <label className="canopy-control">Sun direction
          <input type="range" min={0} max={360} aria-label="Sun direction" value={sun.azimuth}
            onChange={e => update({ sun: { ...sun, azimuth: Number(e.target.value) } })}/>
          <span>{sun.azimuth}°</span>
        </label>
        <label className="canopy-control">Sun elevation
          <input type="range" min={10} max={85} aria-label="Sun elevation" value={sun.elevation}
            onChange={e => update({ sun: { ...sun, elevation: Number(e.target.value) } })}/>
          <span>{sun.elevation}°</span>
        </label>
        <p className="model-summary">Direction runs clockwise from north. Shadows use the visible models on {terrain ? "estimated terrain" : "level ground"}.
          {satellite && " The photo also has its own shadows."}</p>
      </details>}
    </div>}
  </section>;
}
