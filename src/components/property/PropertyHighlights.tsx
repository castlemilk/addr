import { Check, EyeOff, ScanLine } from "lucide-react";
import type { AddressEnrichment } from "@/lib/address-enrichment";
import { PROPERTY_LAYERS, outlineArea, type PropertyLayer } from "@/lib/property-layers";
import type { PropertyMapping } from "@/lib/property-register";
import type { SelectedRoof } from "@/lib/property-roof";

type Props = {
  metrics: ReturnType<typeof propertyMetrics>;
  source?: string;
  onInspectPhoto?: () => void;
  mapping?: PropertyMapping | null;
  hiddenLayers: PropertyLayer[];
  onToggleLayer?: (role: PropertyLayer) => void;
};

export function propertyMetrics(doc?: AddressEnrichment, selected?: SelectedRoof | null, mapping?: PropertyMapping | null) {
  const canopy = mapping?.canopy;
  // Suggested, shared and ambiguous allocations need review before a roof can be attributed.
  const roof = doc?.allocation?.status === "matched" ? doc.primary_roof : null;
  const area = roof?.area_m2;
  const trees = doc?.trees.count_on_lot;
  const metrics: { title: string; value: string; summary?: string }[] = [];
  if (selected) {
    const { building, surface, aerial } = selected;
    const { plan, peak, surface: cover } = surface.measurements;
    const massing = building === aerial?.building && !building.rooflineParts?.length;
    metrics.push({ title: "Roof footprint", value: plan.toFixed(1) + " m²", summary: "Roof" });
    if (!massing) {
      const shape = building.roofType;
      metrics.push({ title: "Roof surface", value: cover.toFixed(1) + " m²" });
      metrics.push({ title: "Peak height", value: peak.toFixed(1) + " m" });
      metrics.push({ title: "Roof shape", value: shape.charAt(0).toUpperCase() + shape.slice(1) });
    }
  } else if (area != null && area > 0) {
    metrics.push({ title: "Saved roof area", value: Math.round(area).toLocaleString("en-AU") + " m²", summary: "Saved roof" });
  }
  if (!selected && roof?.roof_type && roof.roof_type !== "unknown") {
    const shape = roof.roof_type.replace(/[-_]+/g, " ").toLowerCase();
    metrics.push({ title: "Roof shape", value: shape.charAt(0).toUpperCase() + shape.slice(1) });
  }
  if (canopy) metrics.push({ title: "Crown centres on lot", value: String(canopy.centres) });
  else if (trees != null) metrics.push({ title: "Tree crowns", value: String(trees) });
  if (roof && doc && doc.solar.count > 0) {
    metrics.push({ title: "Solar arrays", value: String(doc.solar.count) });
  }
  const site = mapping?.propertyIds.length === 1 && mapping.outlines.features.find(f => f.properties?.role === "property");
  const areaM2 = site && outlineArea(site.geometry);
  if (areaM2) metrics.push({ title: "Lot area", value: Math.round(areaM2).toLocaleString("en-AU") + " m²", summary: "Lot" });
  const side = mapping?.street?.length === 1 ? mapping.street[0] : null;
  if (side?.strip) metrics.push({ title: "Nature strip width", value: side.strip.width.toFixed(1) + " m", summary: "Strip" });
  else if (side?.length) metrics.push({ title: "Street frontage", value: side.length.toFixed(1) + " m", summary: "Frontage" });
  return metrics;
}

export default function PropertyHighlights({ metrics, source, mapping, hiddenLayers, onToggleLayer, onInspectPhoto }: Props) {
  const layers = PROPERTY_LAYERS.filter(layer => mapping?.outlines.features.some(f => f.properties?.role === layer.role));
  return <>
    {metrics.length > 0 && <section className="property-estimates" aria-label="Property estimates">
      <div className="property-caption">
        <h2>Property estimates</h2>
        <span>{source ?? (mapping ? "Property register" : "Saved analysis")}</span>
      </div>
      <dl>
        {metrics.map(({ title, value }) => <div key={title}><dt>{title}</dt><dd>{value}</dd></div>)}
      </dl>
    </section>}
    {layers.length > 0 && onToggleLayer && <section className="property-outlines" aria-label="Property outlines">
      <div className="property-caption">
        <h2>Property outlines</h2>
        <span>{layers.filter(layer => !hiddenLayers.includes(layer.role)).length} of {layers.length} visible</span>
      </div>
      <div className="property-legend">
        {layers.map(({ role, colour, name }) => {
          const visible = !hiddenLayers.includes(role);
          return <button type="button" key={role} onClick={() => onToggleLayer(role)} aria-pressed={visible}>
            <span style={{ background: colour }} aria-hidden="true" />{name}
            {visible ? <Check size={15} aria-hidden="true" /> : <EyeOff size={15} aria-hidden="true" />}
          </button>;
        })}
      </div>
      {mapping?.canopy && mapping.canopy.crowns > 0 && <p className="property-hint">
        {mapping.canopy.crowns === 1 ? "1 crown outline overlaps" : mapping.canopy.crowns + " crown outlines overlap"} the lot.
        {" "}{mapping.canopy.centres === 1 ? "1 centre is" : mapping.canopy.centres + " centres are"} inside
        {mapping.canopy.coverage < 1 ? " in this partial scan" : ""}.</p>}
      {onInspectPhoto ? <button type="button" className="property-check" onClick={onInspectPhoto}>
        <ScanLine size={16} aria-hidden />Check roof on aerial photo
      </button> : <p className="property-hint">Select an outline on the map to inspect it.</p>}
    </section>}
  </>;
}
