import { insidePhoto } from "./photo";
export { insidePhoto } from "./photo";
import { readDisplayFit, sceneRoofForObject } from "../address-scene-roof";
import { mapSnapshot } from "./snapshot";
import {
  polygonIssues, SCENE_CLASSES, transformPoint,
  type SceneKind, type SceneModelSnapshot, type SceneObject, type ScenePoint, type SceneReview,
} from "../scene-types";
import { sceneVisibility } from "../scene-visibility";
import { registration } from "../studio-site";
import { mapCatalogue, nearbyCaptures, type Binding, type Frame, type Link } from "./catalogue";
import { extent, Footprints } from "./coverage";
import { canopyPatch, treeEvidence } from "./vicmap";
import { DETAIL_RADIUS, type Footprint, type MapCapture, type MapObject, type MapRoof, type Neighbourhood, type Origin } from "./types";

type Scan = { model: SceneModelSnapshot; review: SceneReview | null; frame: Frame; photo: MapCapture };
type Candidate = Footprint & {
  scan: Scan; object: SceneObject; reviewed: boolean; link?: Link;
  priority: number; distance: number; footprintOnly: boolean;
};
const hash = /^[0-9a-f]{64}$/;

/** A small, near-square bank is also consistent with a vent or hot-water
 * unit. Show it on an opt-in fixture layer, keeping the original detection
 * and mounting plane. The area and fill checks follow object-hints-v2. */
function possibleFixture(object: SceneObject) {
  const { width_m: width, length_m: length, area_m2: area } = object.model;
  return object.kind === "solar_panel" && (area < 1.2 || area / (width * length) < .70 ||
    (area < 8 && width / length > .72 && (object.score ?? 0) < .8));
}

/** Display checks for unreviewed masks. Reject fragments which cannot
 * support a full vehicle or paving segment. A dark circular garden object
 * or a sliver of neutral asphalt needs stronger evidence than a pool. */
function plausibleObject(object: SceneObject) {
  const { area_m2: area, width_m, length_m, color } = object.model;
  const width = Math.min(width_m, length_m), length = Math.max(width_m, length_m);
  if (object.kind === "car" && !object.clipped_by_frame && (!object.visibility || object.visibility === "full")) {
    if (area < 3.2 || width < 1.1 || length < 2.5) return false;
  }
  if (["road", "driveway", "vegetation", "footpath"].includes(object.kind) && area < 1) return false;
  if (object.kind !== "pool" && object.kind !== "water") return true;
  if (!/^#[0-9a-f]{6}$/i.test(color) || area < 2) return false;
  const rgb = parseInt(color.slice(1), 16);
  const red = rgb >> 16, green = (rgb >> 8) & 255, blue = rgb & 255;
  if (green <= red || blue < green - 12 || blue - red < 12) return false;
  const weakColour = blue - red < 24;
  const smallOrNarrow = area < 4 || length > width * 5;
  return !(weakColour || smallOrNarrow) || (object.score ?? 0) >= .85;
}

export function registerScan(origin: Origin, binding: Binding, model: SceneModelSnapshot, review: SceneReview | null): Scan | null {
  if (model.id !== binding.scene || !hash.test(binding.signature) || !hash.test(binding.image_sha) ||
      model.model_signature !== binding.signature || model.image_sha256 !== binding.image_sha ||
      (review && review.model_signature !== model.model_signature)) return null;
  const { image_width: width, image_height: height, pixel_to_meters: a } = model;
  if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 16384) ||
      a.length !== 3 || !a.every(p => p.length === 2 && p.every(Number.isFinite)) ||
      Math.abs(a[0][0] * a[1][1] - a[1][0] * a[0][1]) < 1e-10) return null;
  const { dx, dy, scale } = registration(model.centroid, origin.lon, origin.lat);
  if (![dx, dy, scale].every(Number.isFinite) || !(scale > 0)) return null;
  const pixelToMeters = a.map(p => p.map(n => n * scale));
  pixelToMeters[2][0] += dx;
  pixelToMeters[2][1] += dy;
  const corners: ScenePoint[] = [[0,0], [0,height], [width,height], [width,0]];
  const box = extent({ ring: corners.map(p => transformPoint(p, pixelToMeters)), holes: [] });
  const frame = { ...binding, west: box.left, east: box.right, north: box.top, south: box.bottom,
    resolution: Math.max(Math.hypot(...pixelToMeters[0]), Math.hypot(...pixelToMeters[1])),
    classes: Object.keys(model.scans).length };
  return { model, review, frame, photo: { width, height, scene: model.id, sha: frame.image_sha,
    provider: model.region?.provider ?? "unknown", pixelToMeters } };
}

function candidates(scans: Scan[], links: Link[], preferred: string[]) {
  const linked = new Map<string, Link | null>();
  for (const link of links) {
    const key = link.scene + "/" + link.object_id;
    linked.set(key, linked.has(key) ? null : link);
  }
  const result: Candidate[] = [];
  const canopy = scans.find(scan => scan.model.id === preferred[0] && scan.model.scans.tree?.status === "complete");
  for (const scan of scans) {
    const { model, review, frame, photo } = scan;
    const owned = (model as SceneModelSnapshot & { owned_object_ids?: string[] }).owned_object_ids;
    const local = (p: ScenePoint) => transformPoint(p, photo.pixelToMeters);
    for (const object of (review ?? model).objects) {
      const { id, kind, status, model: dimensions } = object;
      if (!SCENE_CLASSES.includes(kind) || status === "superseded" || status === "needs_adjustment") continue;
      const reviewed = status === "confirmed" && object.geometry_reviewed;
      const veto = status === "rejected";
      if (!reviewed && !veto && !plausibleObject(object)) continue;
      const link = linked.get(model.id + "/" + id) ?? undefined;
      if (!veto && !reviewed && (model.scans[kind]?.status !== "complete" || (owned && !owned.includes(id) && !link))) continue;
      if (!veto && (object.review_issues?.length || !Number.isFinite(dimensions.height_m) ||
          dimensions.height_m < 0 || dimensions.height_m > 150 || !Number.isFinite(dimensions.base_m) ||
          Math.abs(dimensions.base_m) > 150)) continue;
      if (polygonIssues(object.ring, photo.width, photo.height, object.holes).length) continue;
      const shape = { ring: object.ring.map(local), holes: object.holes?.map(h => h.map(local)) ?? [] };
      const { x, y } = extent(shape);
      const distance = Math.hypot(x, y);
      if (distance > DETAIL_RADIUS) continue;
      const visibility = sceneVisibility(object, model);
      const partial = visibility.partial || !!object.clipped_by_frame;
      if (kind === "building" && partial && !veto) continue;
      // A scan selected for the property's crown outlines owns this part of
      // the canopy. Do not invent additional trees by pooling other flights.
      const primary = kind === "tree" ? scan === canopy : preferred.includes(model.id);
      if (kind === "tree" && !primary && !reviewed && !veto && canopy && insidePhoto(x, y, canopy.photo, 3)) continue;
      const fitted = object.roof_annotation || object.roof_parts?.length;
      const priority = (veto ? 100 : reviewed ? 90 : 0) + (link ? 30 : 0) +
        (kind === "building" ? fitted ? 8 : 0 : primary ? 10 : 0) +
        (partial ? -15 : 0) + Math.min(2, .2 / frame.resolution) + (object.score ?? 0);
      result.push({ ...shape, scan, object, reviewed, link, priority, distance,
        footprintOnly: visibility.footprintOnly || !!object.clipped_by_frame });
    }
  }
  return result.sort((a, b) => b.priority - a.priority || a.distance - b.distance);
}

async function readRoof({ scan: { model, review }, object, link, reviewed }: Candidate): Promise<MapRoof | null> {
  const fit = await readDisplayFit(model, review, object.id);
  const attributed = sceneRoofForObject(object.id, model, review, fit, link)?.roof;
  // A source conflict can remove a household link while the independently
  // valid, unattributed building remains visible.
  const roof = attributed ?? (link ? sceneRoofForObject(object.id, model, review, fit)?.roof : undefined);
  if (!roof) return null;
  return { scene: model.id, id: object.id, kind: "building", building: roof.building,
    reviewed, uncertain: roof.uncertain, defaultHeight: roof.heightSource === "class-prior",
    match: attributed && link && { id: link.id, uuid: link.uuid, name: link.full_address,
      lon: link.lon, lat: link.lat, mapped: link.mapped ? JSON.parse(link.mapped) : undefined } };
}

type Scope = "map" | "property";
export async function combineScans(origin: Origin, scans: Scan[], links: Link[], preferred: string[], scope: Scope = "map") {
  const masks = new Map<SceneKind, Footprints<Candidate>>();
  const items: { item: MapRoof | MapObject; distance: number }[] = [];
  for (const c of candidates(scans, links, preferred)) {
    const { object, scan, ring, holes, reviewed, footprintOnly, distance } = c;
    const { kind, id, model } = object, scene = scan.model.id;
    // A pool and an open-water proposal over the same pixels describe one surface.
    const group = kind === "water" ? "pool" : kind;
    const mask = masks.get(group) ?? new Footprints<Candidate>();
    masks.set(group, mask);
    if (mask.match(c, kind === "building" ? .35 : .5, other =>
      other.scan !== scan || other.object.kind !== kind)) continue;
    if (object.status === "rejected") { mask.add(c); continue; }
    const item = kind === "building" ? await readRoof(c) : {
      id, scene, reviewed, kind, model, ring, holes, footprintOnly, parent: object.parent_id,
      possibleFixture: !reviewed && possibleFixture(object) || undefined,
    };
    if (!item) continue;
    const patch = item.kind !== "building" && canopyPatch(item);
    items.push({ item: patch ? { ...item, footprintOnly: true, canopyPatch: true } : item, distance });
    mask.add(c);
  }
  // Keep the centre useful on dense streets. Cap the GPU and transfer cost
  // independently so road segments cannot push all the roofs out of view.
  // The property reader intersects footprints on the server before transfer.
  // A display cap here would hide long paths and large crowns on the street.
  const roofs: MapRoof[] = [], objects: MapObject[] = [];
  let limited = false;
  for (const { item } of items.sort((a, b) => a.distance - b.distance)) {
    if (item.kind === "building" && (scope==="property" || roofs.length < 180)) roofs.push(item);
    else if (item.kind !== "building" && (scope==="property" || objects.length < 550)) objects.push(item);
    else limited = true;
  }
  return { origin, roofs, objects, captures: scans.map(s => s.photo), limited };
}

export async function readNeighbourhood(origin: Origin, preferred: string[], signal?: AbortSignal, scope: Scope = "map"): Promise<Neighbourhood> {
  const { frames, links } = mapCatalogue(origin, preferred);
  const scans: Scan[] = [];
  let unavailable = 0;
  for (const frame of frames.length ? frames : nearbyCaptures(origin, preferred)) {
    signal?.throwIfAborted();
    try {
      const { model, review } = await mapSnapshot(frame.scene);
      const scan = registerScan(origin, frame, model, review);
      if (!scan) { unavailable++; continue; }
      const { west, east, north, south } = scan.frame;
      if (Math.hypot(Math.max(0, west, -east), Math.max(0, south, -north)) <= DETAIL_RADIUS) scans.push(scan);
    } catch {
      // A missing or changing capture must not remove other valid coverage.
      unavailable++;
    }
  }
  signal?.throwIfAborted();
  const data = await combineScans(origin, scans, links, preferred, scope);
  signal?.throwIfAborted();
  return { ...data, unavailable, ...treeEvidence(origin,data.objects) };
}
