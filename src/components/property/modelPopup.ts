import type { Map as MapLibreMap, MapMouseEvent } from "maplibre-gl";
import { lotDetails } from "@/lib/property-layers";
import type { RealRoofLayer } from "@/lib/real-roof-layer";
import { OBJECT_TITLES, VICMAP_TREES } from "@/lib/map-estimates/types";
import { featurePopup, groundReading } from "./featurePopup";

export function modelPopup(
  map: MapLibreMap, event: MapMouseEvent, hit: NonNullable<ReturnType<RealRoofLayer["pick"]>>,
  select: () => void, crown?: { share?: number; centred?: boolean } | null,
) {
  const panel = document.createElement("div");
  panel.className = "map-feature-info";
  const title = document.createElement("strong");
  title.textContent = hit.canopyPatch ? "Canopy patch" : OBJECT_TITLES[hit.kind];
  panel.append(title);
  const line = (text: string) => {
    const p = document.createElement("p");
    p.textContent = text;
    panel.append(p);
  };
  if (hit.survey) {
    const { height, radius, ufi } = hit.survey;
    line(`${height.toFixed(2)} m above ground · 2017–18 LiDAR`);
    line(`2019 position · ${radius.toFixed(2)} m historical crown radius`);
    line("This tree may have changed or been removed.");
    line("UFI "+ufi);
    const link = document.createElement("a");
    link.textContent = "Vicmap Tree Urban · State of Victoria";
    link.href = VICMAP_TREES;
    link.target = "_blank";
    link.rel = "noreferrer";
    panel.append(link);
  } else {
    line(`${hit.source} · ${hit.area.toLocaleString("en-AU", { maximumFractionDigits: 1 })} m² in plan`);
  }
  if (hit.pin?.name) line(hit.pin.name);
  if (hit.kind === "building") {
    if (hit.form && hit.surface) {
      const form = hit.form.charAt(0).toUpperCase() + hit.form.slice(1);
      line(`${form} · ${hit.surface.toFixed(1)} m² roof surface`);
      if (hit.uncertain) line("Roof shape is uncertain.");
    } else line("Approximate shape from the footprint.");
  }
  if (hit.canopyPatch) {
    line("This large outline may contain several trees. Individual heights and trunk positions are unresolved.");
    if (hit.patchHeights) {
      const { count, low, median, high } = hit.patchHeights;
      line(count === 1 ? `One 2019 position · ${low.toFixed(2)} m from 2017–18 LiDAR.` :
        `${count} positions from 2019 · 2017–18 LiDAR heights ${low.toFixed(2)}–${high.toFixed(2)} m. Median ${median.toFixed(2)} m.`);
    }
  } else if (hit.footprintOnly) line("Only the visible portion is shown.");
  else if (hit.roofPatch) line("This outline crosses roof planes. A single mounting angle could not be established.");
  else if (hit.elevation != null) {
    line(`Estimated top ${hit.elevation.toFixed(1)} m above ground` +
      (hit.tilt == null ? "." : ` at ${Math.round(hit.tilt)}° tilt.`));
  } else if (hit.height != null && ["building", "tree", "car", "vegetation"].includes(hit.kind)) {
    const height = hit.height.toFixed(1) + " m";
    if (hit.kind === "building") {
      line(`Estimated peak ${height}${hit.defaultHeight ? " using a typical eave height" : ""}.`);
    } else if (hit.vicmap) {
      const lidar = `${hit.vicmap.height.toFixed(1)} m from a 2017–18 Vicmap LiDAR match`;
      line(hit.historical ? `Showing ${lidar}. Crown size suggests ${height}.`
        : `Showing ${height} from crown size. Compare with ${lidar} in Layers.`);
    } else if (hit.defaultHeight) {
      line(`Estimated height ${height}${hit.kind === "tree" ? " from crown size" : " using a typical value"}.`);
    } else line(`Model height ${height}.`);
  }
  if (hit.groundBelow !== undefined) {
    panel.append(hit.kind === "tree" && !hit.footprintOnly && hit.ground != null
      ? groundReading("Ground at trunk", hit.ground)
      : groundReading("Ground below", hit.groundBelow));
  }
  if (crown && !hit.canopyPatch) lotDetails(crown).forEach(line);
  else if (hit.kind === "tree" && !hit.canopyPatch) line("A crown can include more than one tree.");
  if (hit.kind === "roof_fixture") line("The outline alone cannot distinguish solar panels from other equipment.");
  if (hit.scene && hit.id) {
    const link = document.createElement("a");
    link.textContent = "Inspect aerial outline";
    const kind = hit.kind === "roof_fixture" ? "solar_panel" : hit.kind;
    link.href = "/scenes?" + new URLSearchParams({ scene: hit.scene, object: hit.id, kind, status: "all" });
    panel.append(link);
  }
  const popup = featurePopup(panel, 10);
  if (crown || (hit.kind === "building" && ((hit.address && hit.pin) || hit.selected))) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = crown ? "View crowns in 3D Studio" : hit.selected ? "Inspect in 3D Studio" : "Select this address";
    button.onclick = () => { popup.remove(); select(); };
    panel.append(button);
  }
  // MapLibre popups sit on the ground. Reproject the selected surface point
  // after the custom layer updates its camera, including on touch rotation.
  const follow = () => {
    const xy = hit.screenPoint();
    if (!xy) { popup.remove(); return; }
    const { x, y } = map.project(popup.getLngLat());
    if (Math.hypot(x - xy[0], y - xy[1]) > .25) popup.setLngLat(map.unproject(xy));
  };
  popup.setLngLat(event.lngLat).setDOMContent(panel).addTo(map);
  map.on("render", follow);
  popup.once("close", () => map.off("render", follow));
  return popup;
}
