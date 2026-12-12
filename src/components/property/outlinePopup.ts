import type { FeatureCollection } from "geojson";
import type { Map as PropertyMap, MapMouseEvent } from "maplibre-gl";
import { canopyView, lotDetails, outlineArea } from "@/lib/property-layers";
import { explorerLink, isDistrictAddress } from "@/lib/explorer/street";
import { featurePopup, inspectGround } from "./featurePopup";

const LABELS = {
  nature_strip: "Nature strip", elevation:"Elevation",
  canopy: "Tree crown", aerial_roof: "Aerial roof outline", building: "Building candidate", property: "Property boundary",
};

/** An outline hit inspects this address, even if another pin is closer to the click. */
export function outlinePopup(
  map: PropertyMap, event: MapMouseEvent, outlines: FeatureCollection, address: { id: number; uuid: string }, openStudio: (role: keyof typeof LABELS) => void,
  terrainVersion?: string,
) {
  const layers = ["selected-property-lines", "selected-property-fill"].filter(id => map.getLayer(id));
  if (!layers.length) return null;
  const hits = map.queryRenderedFeatures(event.point, { layers });
  // Prefer the edge the user chose, then smaller objects above the building.
  const hit = hits.find(f => f.layer.id === "selected-property-lines")
    ?? hits.find(f => f.properties.role === "canopy")
    ?? hits.find(f => f.properties.role !== "property") ?? hits[0];
  if (!hit) return null;
  const role = hit.properties.role as keyof typeof LABELS;
  const feature = outlines.features.find(({ properties: p }) => p?.role === role &&
    String(p?.id ?? p?.pfi) === String(hit.properties.id ?? hit.properties.pfi));
  if (!feature || !Object.hasOwn(LABELS, role)) return null;

  const props = feature.properties ?? {};
  const content = document.createElement("div");
  content.className = "map-feature-info";
  const title = document.createElement("strong");
  title.textContent = role !== "nature_strip" ? LABELS[role] : props.part !== "Frontage" ? props.part
    : props.width ? "Nature strip" : "Street frontage";
  content.append(title);
  const describe = (text: string) => {
    const line = document.createElement("p");
    line.textContent = text;
    content.append(line);
  };
  const interior = role === "property" && terrainVersion && hit.layer.id === "selected-property-fill";
  const area = !interior && outlineArea(feature.geometry);
  if (area) describe(`Approx. ${Math.round(area).toLocaleString("en-AU")} m² in plan`);
  if (!interior && role === "property" && props.id) describe(`Property record ${props.id}`);
  if (role === "building") describe("A mapped footprint can serve more than one address.");
  const popup = featurePopup(content, 12);
  if (terrainVersion && !String(props.id).startsWith("contour-")) {
    inspectGround(content, popup, event.lngLat, terrainVersion);
  }
  if (role === "elevation" || interior) {
    title.textContent = interior ? "Point on lot" : props.part;
    describe(interior ? "Vicmap estimate · 1970s–80s" :
      "Estimated ground above Australian Height Datum, based on 1970s–80s Vicmap data.");
    const link=document.createElement("a");
    link.href = explorerLink(address, "elevation", interior ? undefined : props.id);
    link.textContent="Explore elevation";
    content.append(link);
  }
  if (role === "nature_strip") {
    describe(`${props.name} · ${props.length.toFixed(1)} m frontage`);
    describe(props.width ? `Estimated ${props.width.toFixed(1)} m to the road edge. Outside the lot.` : "No reliable road edge. Only the frontage is mapped.");
    const link = document.createElement("a");
    link.href = explorerLink(address, "street",props.id);
    link.textContent = props.width ? "Explore the nature strip" : "Explore the frontage";
    content.append(link);
  }
  lotDetails(props).forEach(describe);
  if (role === "canopy") {
    if (props.scene) {
      const link = document.createElement("a");
      link.href = canopyView(props.scene, isDistrictAddress(address.uuid) ? undefined : address.id);
      link.textContent = "Inspect the tree scan";
      content.append(link);
    }
  } else if (role === "aerial_roof") {
    describe(props.model ? "Inspect these same edges on the 3D roof." : "No 3D model is linked to this outline.");
  }

  if (role === "aerial_roof" || role === "building" || role === "canopy") {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = role === "canopy" ? "View crowns in 3D"
      : role === "aerial_roof" && props.model ? "View this roof in 3D" : "View site in 3D";
    button.onclick = () => { popup.remove(); openStudio(role); };
    content.append(button);
  }
  return popup.setLngLat(event.lngLat).setDOMContent(content).addTo(map);
}
