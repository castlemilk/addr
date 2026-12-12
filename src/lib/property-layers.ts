/** Shared legend for the property register and the selected-property map source. */
export const PROPERTY_LAYERS = [
  { role: "property", name: "Lot boundary", colour: "#2563eb" },
  { role: "building", name: "Buildings", colour: "#c97605" },
  { role: "aerial_roof", name: "Aerial roof", colour: "#e23691" },
  { role: "canopy", name: "Tree crowns", colour: "#168345" },
] as const;
export type PropertyLayer = (typeof PROPERTY_LAYERS)[number]["role"] | "nature_strip" | "elevation";

export function canopyView(scene: string, addressId?: number) {
  return `/scenes?scene=${encodeURIComponent(scene)}${addressId === undefined ? "" : "&address=" + addressId}&kind=tree&status=all&layer=model&lots=lot`;
}

/** The register intersects the complete photographed shape with the lot.
 * A crown's estimated trunk can be on either side of that boundary. */
export function lotDetails({ share, centred }: { share?: number; centred?: boolean }) {
  const lines: string[] = [];
  if (typeof share === "number" && share >= 0 && share <= 1) {
    lines.push(`${Math.round(share * 100)}% of this outline overlaps the lot.`);
  }
  if (typeof centred === "boolean") {
    lines.push(centred ? "The crown centre is inside the lot." : "The crown centre is outside the lot.");
  }
  return lines;
}

/** Local plan area, computed from the original outline, never the clipped render tile.
 * Subtract interior rings regardless of winding. Suitable for site-scale comparisons. */
export function outlineArea(geometry: import("geojson").Geometry) {
  const polygons = geometry.type === "Polygon" ? [geometry.coordinates]
    : geometry.type === "MultiPolygon" ? geometry.coordinates : [];
  let total = 0;
  for (const polygon of polygons) {
    const origin = polygon[0]?.[0];
    if (!origin) continue;
    const [lon, lat] = origin;
    const squareMetres = 111320 ** 2 * Math.cos(lat * Math.PI / 180);
    polygon.forEach((ring, index) => {
      let area = 0;
      for (let i = 1; i < ring.length; i++) {
        const [x1, y1] = ring[i - 1], [x2, y2] = ring[i];
        area += (x1 - lon) * (y2 - lat) - (x2 - lon) * (y1 - lat);
      }
      total += Math.abs(area) * squareMetres / 2 * (index === 0 ? 1 : -1);
    });
  }
  return Number.isFinite(total) && total > 0 ? total : null;
}
