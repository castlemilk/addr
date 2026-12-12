import { statSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { MultiPolygon, Polygon } from "geojson";

export type StreetSite = {
  name: string;
  lot: string;
  roof: string;
  area: number;
  trees: string[];
  url?: string;
  pfi?: number;
};
export type StreetSample = { sites: StreetSite[]; background: string; context: string; illustrated: boolean };

const file = path.join(process.cwd(), "data/property-register/mooroolbark/current.sqlite");
const centre = { lat: -37.78206444, lon: 145.3127594 }; // Aintree Street
const east = 111320 * Math.cos(centre.lat * Math.PI / 180);
let cached: { version: string; sample: StreetSample } | undefined;

// A 300 x 200 metre drawing. Compute area before rounding the display paths.
function project(source: string) {
  const geometry = JSON.parse(source) as Polygon | MultiPolygon;
  const polygons = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
  let area = 0;
  const paths: string[] = [];
  for (const polygon of polygons) polygon.forEach((ring, index) => {
    const projected = ring.map(([lon, lat]) =>
      [150 + (lon - centre.lon) * east, 100 - (lat - centre.lat) * 111320]);
    const twice = projected.reduce((sum, [x,y], i) => {
      const next = projected[(i+1) % projected.length];
      return sum + x * next[1] - y * next[0];
    }, 0);
    area += Math.abs(twice / 2) * (index ? -1 : 1);
    paths.push("M" + projected.slice(0,-1).map(p => p.map(n => +n.toFixed(1)).join(",")).join(" ") + "Z");
  });
  return { path: paths.join(""), area };
}

type Row = {
  site: string; footprint: string | null; surface: number; local_id: number; local_uuid: string;
  pfi: number; title: string; address_result: string;
};

function street(db: DatabaseSync) {
  const rows = db.prepare(`SELECT s.geometry AS site, a.geometry AS footprint, c.surface, l.local_id,
    l.local_uuid, c.pfi, c.title, c.address_result FROM local_link l JOIN coverage c USING (pfi)
    JOIN surface s ON s.id=c.surface LEFT JOIN aerial a ON a.id=c.aerial_id AND a.complete
    WHERE abs(l.lat-?) < .00071 AND abs(l.lon-?) < .00136 ORDER BY c.title, l.local_id`)
    .all(centre.lat, centre.lon) as Row[];
  const trees = db.prepare(`SELECT t.geometry FROM canopy_overlap o JOIN canopy t USING (scene,object_id)
    WHERE o.surface=? AND o.centred ORDER BY o.object_id`);
  const sites: StreetSite[] = [];
  const background = new Set<string>();
  const unique = new Map<number, number>();
  for (const row of rows) unique.set(row.surface, 1 + (unique.get(row.surface) ?? 0));
  for (const row of rows) {
    const lot = project(row.site).path;
    if (row.address_result !== "both_sources" || unique.get(row.surface) !== 1 || !row.footprint) {
      background.add(lot);
      continue;
    }
    const roof = project(row.footprint);
    const crowns = trees.all(row.surface) as { geometry: string }[];
    sites.push({
      name: row.title.replace(/ MOOROOLBARK 3138$/i, "").toLowerCase().replace(/\b[a-z]/g, c => c.toUpperCase()),
      lot, roof: roof.path, area: roof.area, trees: crowns.map(t => project(t.geometry).path),
      url: `/map?address=${row.local_id}&addressUuid=${encodeURIComponent(row.local_uuid)}`, pfi: row.pfi,
    });
  }
  // Complete the street edges with muted neighbouring parcels. Only the
  // independently matched inner lots participate in the filters and counts.
  const neighbours = db.prepare(`SELECT DISTINCT c.surface, s.geometry AS site, f.geometry AS mapped
    FROM local_link l JOIN coverage c USING (pfi) JOIN surface s ON s.id=c.surface
    LEFT JOIN footprint f ON f.id=c.mapped_id
    WHERE abs(l.lat-?) < .00112 AND abs(l.lon-?) < .00194`)
    .all(centre.lat, centre.lon) as { surface: number; site: string; mapped?: string }[];
  let context = "";
  for (const row of neighbours) {
    if (unique.has(row.surface)) continue;
    background.add(project(row.site).path);
    if (row.mapped) context += project(row.mapped).path;
  }
  return { sites, background: [...background].join(""), context, illustrated: false };
}

/** The landing page also runs on instances without the district register.
 * A schematic on these installations never links fictional lots to people. */
function illustration(): StreetSample {
  const sites = Array.from({ length: 36 }, (_, i) => {
    const col = i % 9, row = Math.floor(i/9);
    const x = 17 + col * 29 + row * 2, y = 12 + row * 41 + (row > 1 ? 11 : 0);
    const w = 11 + i * 5 % 8, h = 10 + i * 7 % 11;
    return {
      name: "Lot " + (i+1), lot: `M${x} ${y}h29v41h-29Z`,
      roof: `M${x+5} ${y+9}h${w}v${h}h-6v5h${6-w}Z`, area: w*h + 5*(w-6),
      trees: i % 3 ? [] : [`M${x+22} ${y+28}a5 5 0 1 1 -10 0a5 5 0 1 1 10 0Z`],
    };
  });
  return { sites, background: "", context: "", illustrated: true };
}

export function neighbourhoodSample(): StreetSample {
  try {
    const stat = statSync(file);
    const version = stat.ino + "/" + stat.mtimeMs;
    if (cached?.version === version) return cached.sample;
    const db = new DatabaseSync(file, { readOnly: true });
    try {
      const sample = street(db);
      if (sample.sites.length) {
        cached = { version, sample };
        return sample;
      }
    } finally {
      db.close();
    }
  } catch {
    // Missing, incomplete or older read-only district files still allow the example.
  }
  return illustration();
}
