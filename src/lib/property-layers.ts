/** Shared legend for the property register and the selected-property map source. */
export const PROPERTY_LAYERS = [
  { role: "property", name: "Lot boundary", colour: "#2563eb" },
  { role: "building", name: "Buildings", colour: "#c97605" },
  { role: "aerial_roof", name: "Aerial roof", colour: "#e23691" },
  { role: "canopy", name: "Tree crowns", colour: "#168345" },
] as const;
export const FLOOD_LAYERS = [
  {role:"flood_plan",name:"Planning",colour:"#dc2858",param:"planning",kind:"planning"},
  {role:"flood_extent",name:"1% AEP study",colour:"#0077d3",param:"study",kind:"study"},
] as const;
export type PropertyLayer = (typeof PROPERTY_LAYERS)[number]["role"] | (typeof FLOOD_LAYERS)[number]["role"] | "nature_strip" | "elevation" | "pin_distance";

/** Never add study or planning geometry to the roof, 3D or annotation inputs. */
export function displayEvidence(outlines:import("geojson").FeatureCollection|undefined,comparison?:import("./sites/types").Assessment) {
  if (!outlines || !comparison) return outlines;
  const {site,release}=comparison;
  const flood=FLOOD_LAYERS.flatMap(({role,kind})=>{
    const shape=site.layers.find(l=>l.kind===kind);
    const planning=kind==="planning";
    const area=planning ? site.planningM2 : site.studyM2;
    const building=planning ? site.planningBuildingM2 : site.studyBuildingM2;
    const source=planning ? "Vicmap "+[...new Set(site.controls.map(c=>c.code))].join(", ")+" · "+release.planningDate :
      "Melbourne Water · "+[...new Set(site.studies.map(c=>c.name+(c.date?" "+c.date.slice(0,4):"")))].join(", ");
    return shape ? [{type:"Feature" as const,geometry:shape.geometry,properties:{role,id:role,area,building,source}}] : [];
  });
  return {type:"FeatureCollection" as const,features:[...flood,...outlines.features]};
}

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

/** Match explore_index.surface_details. Every part uses the latitude of the
 * whole outline's centroid. Moving the address pin only moves the drawing. */
export function outlineAreas(geometry: import("geojson").Geometry): number[] {
  const polygons = geometry.type === "Polygon" ? [geometry.coordinates]
    : geometry.type === "MultiPolygon" ? geometry.coordinates : [];
  const origin = polygons[0]?.[0]?.[0];
  if (!origin) return [];
  const [lon,lat] = origin;
  const parts: number[] = [];
  let moment = 0;
  for (const polygon of polygons) {
    let part = 0;
    for (const [index,ring] of polygon.entries()) {
      const last = ring[ring.length-1];
      if (ring.length<4 || last[0]!==ring[0][0] || last[1]!==ring[0][1]) return [];
      let twiceArea = 0, north = 0;
      for (let i = 1; i < ring.length; i++) {
        const [x1, y1] = ring[i - 1], [x2, y2] = ring[i];
        const cross = (x1 - lon) * (y2 - lat) - (x2 - lon) * (y1 - lat);
        twiceArea += cross;
        north += (y1 - lat + (y2 - lat)) * cross;
      }
      // The first ring encloses the parcel. Every other ring removes area
      // and first moment, regardless of its winding.
      const sign = Math.sign(twiceArea) * (index===0 ? 1 : -1);
      part += sign * twiceArea;
      moment += sign * north;
    }
    if (!(part>0) || !Number.isFinite(part)) return [];
    parts.push(part);
  }
  const total = parts.reduce((sum,part)=>sum+part,0);
  const centre = lat + moment / (3 * total);
  if (!Number.isFinite(centre) || Math.abs(centre)>=90) return [];
  const scale = 111320 ** 2 * Math.cos(centre * Math.PI / 180) / 2;
  return parts.map(part=>part * scale);
}

export function outlineArea(geometry: import("geojson").Geometry) {
  const parts = outlineAreas(geometry);
  return parts.length ? parts.reduce((sum,part)=>sum+part,0) : null;
}
