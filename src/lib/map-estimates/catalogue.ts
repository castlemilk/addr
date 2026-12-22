import { existsSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ScenePoint } from "../scene-types";
import { landUseFor } from "../mooroolbark";
import { localRegisterFile } from "../register-files";
import { DETAIL_RADIUS, type Origin } from "./types";

export type Link = Origin & {
  id: number; uuid: string; full_address: string; scene: string; object_id: string; mapped: string | null;
};
export type Binding = { scene: string; image_sha: string; signature: string };
type Image = Binding & { resolution: number; corners: string; classes: number };
export type Frame = Binding & {
  west: number; south: number; east: number; north: number; classes: number; resolution: number;
};
const MAX_FRAMES = 14;
const metres = 40075016.686 / 360;
const distance = (x: number, y: number, f: Frame) =>
  Math.hypot(Math.max(0, f.west - x, x - f.east), Math.max(0, f.south - y, y - f.north));

/** Many training crops can cover the same street. Reserve slots for the
 * selected scans and linked roofs, then cover gaps instead of taking the
 * nearest N crops. This keeps the read budget fixed at every zoom. */
export function chooseFrames(nearby: Frame[], preferred: string[], links: Link[]) {
  const frames = new Map(nearby.map(f => [f.scene, f]));
  const selected = new Set<Frame>();
  for (const id of preferred.concat(links.map(l => l.scene))) {
    const frame = frames.get(id);
    if (frame) selected.add(frame);
    if (selected.size >= MAX_FRAMES - 5) break;
  }
  const grid: { x: number; y: number; quality: number }[] = [];
  for (let x = -140; x <= 140; x += 20) for (let y = -140; y <= 140; y += 20) {
    if (Math.hypot(x, y) <= DETAIL_RADIUS) grid.push({ x, y, quality: 0 });
  }
  const quality = (frame: Frame, x: number, y: number) => {
    const edge = Math.min(x - frame.west, frame.east - x, y - frame.south, frame.north - y);
    if (edge <= 0) return 0;
    return Math.min(1, edge / 12) * Math.min(1, .12 / frame.resolution) * (frame.classes > 3 ? 1 : .65);
  };
  const cover = (frame: Frame) => {
    for (const p of grid) p.quality = Math.max(p.quality, quality(frame, p.x, p.y));
  };
  selected.forEach(cover);
  while (selected.size < MAX_FRAMES) {
    let best: Frame | undefined, gain = 0;
    for (const frame of frames.values()) {
      if (selected.has(frame)) continue;
      let total = 0;
      for (const p of grid) {
        total += Math.max(0, quality(frame, p.x, p.y) - p.quality) / (1 + Math.hypot(p.x, p.y) / 60);
      }
      if (total > gain) { best = frame; gain = total; }
    }
    if (!best) break;
    selected.add(best);
    cover(best);
  }
  return Array.from(selected);
}

/** The published register provides the spatial index, including the image and
 * prediction hashes. Never scan every scene directory on a pan or accept an
 * arbitrary scene path from the browser. */
export function mapCatalogue(origin: Origin, preferred: string[],
  file = path.join(process.cwd(), "data/property-register/mooroolbark/current.sqlite")) {
  if (!existsSync(file)) return { frames: [], links: [] };
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    const { lat, lon } = origin, east = metres * Math.cos(lat * Math.PI / 180);
    const images = db.prepare(`SELECT i.scene, i.image_sha, i.signature, i.resolution, i.corners, count(s.kind) AS classes
      FROM imagery i JOIN completed_scan s ON s.scene=i.scene WHERE i.corners IS NOT NULL
      GROUP BY i.scene ORDER BY i.scene`).all() as Image[];
    const frames: Frame[] = [];
    for (const { corners, ...image } of images) {
      const points = JSON.parse(corners) as ScenePoint[];
      if (!points?.length || !(image.resolution > 0)) continue;
      const xs = points.map(p => (p[0] - lon) * east), ys = points.map(p => (p[1] - lat) * metres);
      const frame = { ...image, west: Math.min(...xs), south: Math.min(...ys), east: Math.max(...xs), north: Math.max(...ys) };
      if (distance(0, 0, frame) <= DETAIL_RADIUS) frames.push(frame);
    }
    if (!frames.length) return { frames, links: [] };
    const dx = DETAIL_RADIUS / east, dy = DETAIL_RADIUS / metres;
    // Only offer a household action for a single pin with independent aerial
    // and mapped support. A verified local link takes precedence over its PFI.
    const rows = db.prepare(`SELECT coalesce(l.local_id,r.address_id) AS id, coalesce(l.local_uuid,r.uuid) AS uuid,
        coalesce(l.full_address,r.full_address) AS full_address, coalesce(l.lon,r.lon) AS lon, coalesce(l.lat,r.lat) AS lat,
        c.pfi,c.government_property,a.scene,a.object_id,
        CASE WHEN i.supported AND r.footprint_count=1 THEN f.geometry END AS mapped
      FROM coverage c JOIN aerial a ON a.id=c.aerial_id JOIN record r ON r.address_id=c.pfi
      LEFT JOIN local_link l ON l.pfi=c.pfi LEFT JOIN footprint f ON f.id=c.mapped_id
      LEFT JOIN intersection i ON i.surface=c.surface AND i.footprint=f.id
      WHERE c.active AND c.numbered AND c.address_result='both_sources' AND r.pin_count=1
        AND r.uuid='vicmap-addr-' || c.pfi AND r.lon BETWEEN ? AND ? AND r.lat BETWEEN ? AND ?
      ORDER BY c.pfi`).all(lon - dx, lon + dx, lat - dy, lat + dy) as (Link & { pfi: number; government_property: string })[];
    const links = rows.filter(row => !landUseFor(row.pfi, row.government_property));
    const range = (p: Origin) => Math.hypot((p.lon - lon) * east, (p.lat - lat) * metres);
    links.sort((a, b) => range(a) - range(b));
    return { frames: chooseFrames(frames, preferred, links), links };
  } finally {
    db.close();
  }
}

/** Beyond the district imagery table the property register has a second,
 * wider set of bound scans. A single indexed canopy vertex gives a cheap
 * search window. Only the capture affine determines actual coverage. */
export function nearbyCaptures({ lat, lon }: Origin, preferred: string[],
  file = localRegisterFile()): Binding[] {
  if (!existsSync(file)) return [];
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    const east = metres * Math.cos(lat * Math.PI / 180);
    const rows = db.prepare(`SELECT id AS scene, image_sha, model_signature AS signature,
        (SELECT json_extract(geometry,'$.coordinates[0][0]') FROM canopy WHERE scene=s.id LIMIT 1) AS sample
      FROM canopy_scene s ORDER BY id`).all() as (Binding & { sample: string | null })[];
    return rows.flatMap(({ sample, ...binding }) => {
      if (!sample) return [];
      const [x, y] = JSON.parse(sample) as ScenePoint;
      const d = Math.hypot((x - lon) * east, (y - lat) * metres);
      // Allow a complete 256 m tile diagonal between the sample and its far edge.
      return d <= DETAIL_RADIUS + 365 ? [{ binding, d: preferred.includes(binding.scene) ? -1 : d }] : [];
    }).sort((a, b) => a.d - b.d).slice(0, MAX_FRAMES).map(r => r.binding);
  } finally {
    db.close();
  }
}
