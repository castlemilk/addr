import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import type { Feature, FeatureCollection, Geometry } from "geojson";
import type { Address } from "./geo-engine";
import type { AerialRoof } from "./deep-3d-model";
import type { Frontage } from "./explorer/street";
import { elevationForSurface } from "./elevation-store";
import type { SiteElevation } from "./elevation";
import { checkPin, type SitePinCheck } from "./pin-check";
import { streetForGeometry } from "./explorer/street-read";
import { localRegisterFile } from "./register-files";

export interface PropertyMapping {
  surfaceKey?: string;
  pinCheck?: SitePinCheck;
  status: string;
  district?: { pfi: number; result: string; hasAerialOutline: boolean; zoneCodes?: string[] };
  aerialRoof?: AerialRoof;
  street?: Frontage[];
  elevation?: SiteElevation;
  surveyMarks?: import("./survey-marks").SurveyMarks;
  pinCount: number;
  propertyIds: string[];
  buildingCount: number;
  buildingCoverage: boolean;
  canopy: {
    scene: string; imageSha: string; modelSignature: string; coverage: number; crowns: number; centres: number;
    fullScans: number; minCrowns: number | null; maxCrowns: number | null; minScene: string | null; maxScene: string | null;
  } | null;
  outlines: FeatureCollection;
  sources: { provider: string; date: string; url: string; sha256: string }[];
}

interface RegisterRow {
  status: string; pin_count: number; property_ids: string; pin_footprints: string;
  footprint_count: number; footprint_coverage: number;
}

/** Each request reads one complete generation. The builder replaces the file atomically. */
export function propertyMapping(address: Address, file = localRegisterFile()): PropertyMapping | null {
  if (!existsSync(file)) return null;
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    const row = db.prepare("SELECT * FROM record WHERE address_id=? AND uuid=? AND full_address=? AND lat=? AND lon=?")
      .get(address.id, address.uuid, address.full_address, address.lat, address.lon) as RegisterRow | undefined;
    if (!row) return null;
    const properties: string[] = JSON.parse(row.property_ids);
    const features: Feature<Geometry>[] = [];
    const sources = new Set<string>();
    const surfaces = db.prepare("SELECT s.id,s.geometry,p.source,p.id AS title FROM property p JOIN surface s ON s.id=p.surface WHERE p.id IN (SELECT value FROM json_each(?)) ORDER BY s.id,p.id")
      .all(row.property_ids) as { id: number; geometry: string; title: string; source: string }[];
    const ids = new Set<number>();
    for (const s of surfaces) {
      sources.add(s.source);
      if (!ids.has(s.id)) features.push({ type: "Feature", geometry: JSON.parse(s.geometry), properties: { role: "property", id: s.title } });
      ids.add(s.id);
    }
    // Only the registered site participates. Candidate footprints and aerial
    // outlines can lie much closer to an offset address pin.
    const pinCheck = surfaces.length===properties.length ? checkPin(address,features.map(f=>f.geometry)) : undefined;
    const shapes = ids.size ? db.prepare(`SELECT f.id,f.geometry,f.source,max(i.share) AS share,max(i.supported) AS supported
      FROM intersection i JOIN footprint f ON f.id=i.footprint WHERE i.surface IN (SELECT value FROM json_each(?)) GROUP BY f.id ORDER BY f.id`).all(JSON.stringify([...ids]))
      : db.prepare("SELECT id,geometry,source,NULL AS share,0 AS supported FROM footprint WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id").all(row.pin_footprints);
    for (const f of shapes) {
      sources.add(String(f.source));
      features.push({ type: "Feature", geometry: JSON.parse(String(f.geometry)), properties: { role: "building", id: f.id, share: f.share, supported: Boolean(f.supported) } });
    }
    // An NSW name match uses a separate government address-to-property join.
    if (properties.some(id => id.startsWith("NSW:"))) {
      for (const s of db.prepare("SELECT id FROM source WHERE provider='NSW address' AND ? BETWEEN json_extract(bounds,'$[0]') AND json_extract(bounds,'$[2]') AND ? BETWEEN json_extract(bounds,'$[1]') AND json_extract(bounds,'$[3]')").all(address.lon,address.lat)) sources.add(String(s.id));
    }
    let canopy: PropertyMapping["canopy"] = null;
    if (properties.length === 1 && db.prepare("SELECT 1 FROM sqlite_schema WHERE name='canopy_view'").get()) {
      const surface = surfaces[0]?.id;
      const scan = surface === undefined ? undefined : db.prepare(`SELECT cs.scene,cs.coverage,s.image_sha,s.model_signature
        FROM canopy_scan cs JOIN canopy_scene s ON s.id=cs.scene WHERE cs.surface=?`).get(surface);
      if (scan && surface !== undefined) {
        const crowns = db.prepare(`SELECT c.object_id,c.geometry,o.share,o.centred FROM canopy_overlap o
          JOIN canopy c ON c.scene=o.scene AND c.object_id=o.object_id WHERE o.surface=? ORDER BY c.object_id`).all(surface);
        const views = db.prepare("SELECT scene,crowns FROM canopy_view WHERE surface=? AND coverage=1 ORDER BY crowns,scene")
          .all(surface) as {scene: string; crowns: number}[];
        const low = views[0], high = views.at(-1);
        canopy = { fullScans: views.length, minCrowns: low?.crowns ?? null, maxCrowns: high?.crowns ?? null,
          minScene: low?.scene ?? null, maxScene: high?.scene ?? null,
          scene: String(scan.scene), imageSha: String(scan.image_sha), modelSignature: String(scan.model_signature),
          coverage: Number(scan.coverage), crowns: crowns.length, centres: crowns.filter(c => c.centred).length };
        for (const c of crowns) features.push({ type: "Feature", geometry: JSON.parse(String(c.geometry)),
          properties: { role: "canopy", id: c.object_id, share: c.share, centred: Boolean(c.centred), scene: scan.scene } });
      }
    }
    // Use the exact single-title outline in every register, as in the area
    // index. Street and elevation releases currently cover Victoria only.
    const lot = properties.length === 1 && surfaces.length === 1 ? surfaces[0].geometry : undefined;
    const surfaceKey = lot ? createHash("sha256").update(lot).digest("hex") : undefined;
    const victoria = properties[0]?.startsWith("VIC:");
    const street = victoria && lot ? streetForGeometry(lot, file) : undefined;
    const elevation = victoria && surfaceKey ? elevationForSurface(surfaceKey) : undefined;
    return { status: row.status, surfaceKey, pinCheck, elevation, pinCount: row.pin_count, propertyIds: properties, buildingCount: row.footprint_count, street,
      buildingCoverage: Boolean(row.footprint_coverage), canopy, outlines: { type: "FeatureCollection", features },
      sources: db.prepare("SELECT provider,date,url,sha256 FROM source WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id")
        .all(JSON.stringify([...sources])) as PropertyMapping["sources"] };
  } finally {
    db.close();
  }
}
