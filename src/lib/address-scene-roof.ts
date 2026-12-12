import { readFile } from "node:fs/promises";
import path from "node:path";
import type { Polygon } from "geojson";
import { ENRICHMENT_ROOT, parseEnrichment } from "./address-enrichment";
import type { AerialRoof, Deep3DBuildingData } from "./deep-3d-model";
import type { Address } from "./geo-engine";
import { sceneLonLat } from "./property-parcels";
import { annotationParts, validAnnotation, type RoofAnnotation } from "./roof-annotations";
import { reconcileRoofSeam } from "./roof-seam";
import { readSceneSnapshot } from "./scene-store";
import { hasConventionalRoof } from "./scene-structure";
import {
  polygonIssues, ringArea, transformPoint, type SceneModelSnapshot, type SceneObject, type ScenePoint, type SceneReview,
} from "./scene-types";

type AddressIdentity = Pick<Address, "id" | "full_address" | "lon" | "lat">;
type Capture = { scene: string; objectId: string; signature: string; imageSha: string };
const sha = /^[0-9a-f]{64}$/;

/** Reuse an independently fitted display result only on its own revision.
 * Changing the eaves, source, gaps or height invalidates it immediately. */
export function displayFit(value: unknown, model: SceneModelSnapshot, object: SceneObject, revision: number) {
  const result = value as {
    binding?: { format: string; scene: string; imageSha: string; signature: string; objectId: string;
      revision: number; ring: ScenePoint[]; holes: ScenePoint[][]; eave: number };
    audit?: { passed: boolean; drainage?: { passed: boolean } };
    annotation?: RoofAnnotation; uncertain?: boolean;
  };
  const b = result?.binding;
  if (!b || b.format !== "address-surface-v1" || b.scene !== model.id || b.signature !== model.model_signature ||
      b.imageSha !== model.image_sha256 || b.objectId !== object.id || b.revision !== revision ||
      object.roof_annotation || object.roof_parts?.length || object.roof_line_edits || object.roof_feedback ||
      object.review_issues?.length || b.eave !== object.model.height_m ||
      JSON.stringify([b.ring, b.holes]) !== JSON.stringify([object.ring, object.holes ?? []]) ||
      result.audit?.passed !== true || !validAnnotation(result.annotation) ||
      (result.annotation.roof_type !== "flat" && result.audit.drainage?.passed !== true)) return null;
  return { annotation: result.annotation, uncertain: result.uncertain !== false };
}

/** A site may be photographed in the capture named after its neighbour. Resolve
 * the actual building ID, never the first or nearest object in that picture. */
export function sceneRoofForAddress(
  address: AddressIdentity, objectId: string, model: SceneModelSnapshot, review: SceneReview | null,
  capture?: Capture | null, fitted?: unknown,
): { roof: AerialRoof; outline: Polygon } | null {
  if (capture && (capture.scene !== model.id || capture.objectId !== objectId ||
      capture.signature !== model.model_signature || capture.imageSha !== model.image_sha256)) return null;
  const result = sceneRoofForObject(objectId, model, review, fitted, address);
  return result && { ...result, roof: { ...result.roof, addressId: address.id } };
}

/** The navigation map can display a physical roof without assigning it to a
 * household. It must pass the same frame, boundary and face checks as Studio. */
export function sceneRoofForObject(
  objectId: string, model: SceneModelSnapshot, review: SceneReview | null,
  fitted?: unknown, address?: AddressIdentity,
): { roof: Omit<AerialRoof, "addressId">; outline: Polygon } | null {
  if (!sha.test(model.model_signature) || !sha.test(model.image_sha256) ||
      (review && review.model_signature !== model.model_signature)) return null;
  const original = model.objects.find(o => o.id === objectId);
  const object = (review ?? model).objects.find(o => o.id === objectId);
  if (!original || !object || !hasConventionalRoof(object) || !["confirmed", "candidate"].includes(object.status) ||
      (address && object.address_id != null && object.address_id !== address.id) ||
      object.clipped_by_frame || (object.visibility && object.visibility !== "full") ||
      object.review_issues?.some(issue => ["outline", "class", "instances", "placement"].includes(issue))) return null;
  const { image_width: width, image_height: height, pixel_to_meters: affine } = model;
  const { ring, holes = [] } = object;
  if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 16384) ||
      affine.length !== 3 || !affine.every(p => p.length === 2 && p.every(Number.isFinite)) ||
      Math.abs(affine[0][0] * affine[1][1] - affine[0][1] * affine[1][0]) < 1e-10 ||
      polygonIssues(ring, width, height, holes).length ||
      ring.some(([x, y]) => x <= .5 || y <= .5 || x >= width - .5 || y >= height - .5)) return null;
  const edited = JSON.stringify([ring, holes]) !== JSON.stringify([original.ring, original.holes ?? []]);
  const reviewed = object.status === "confirmed" && object.geometry_reviewed;
  // An unbound allocation cannot be carried onto a different, unfinished drawing.
  if (edited && !reviewed && (!address || object.address_id !== address.id)) return null;

  const metres = ring.map(point => transformPoint(point, affine));
  const xs = metres.map(p => p[0]), ys = metres.map(p => p[1]);
  const mid: ScenePoint = [(Math.max(...xs) + Math.min(...xs)) / 2, (Math.max(...ys) + Math.min(...ys)) / 2];
  const local = ([x, y]: ScenePoint): ScenePoint => [x - mid[0], y - mid[1]];
  const [lon, lat] = sceneLonLat(mid, { centroid: model.centroid, pixel_to_meters: [[1, 0], [0, 1], [0, 0]] });
  if (![lon, lat].every(Number.isFinite) || (address &&
      Math.hypot((lon - address.lon) * Math.cos(lat * Math.PI / 180), lat - address.lat) * 111320 > 150)) return null;
  const ringMeters = metres.map(local);
  const holesMeters = holes.map(h => h.map(p => local(transformPoint(p, affine))));
  const areaM2 = ringArea(ringMeters) - holesMeters.reduce((total, h) => total + ringArea(h), 0);
  if (!(areaM2 >= 1 && areaM2 < 100000)) return null;
  const base = object.model.base_m, eaveHeight = object.model.height_m + base;
  if (!Number.isFinite(eaveHeight) || eaveHeight <= 0 || eaveHeight > 150) return null;
  const fit = displayFit(fitted, model, object, review?.revision ?? 0);
  const annotation = object.roof_annotation ?? fit?.annotation;
  // A saved graph takes precedence. Never revive earlier parts under an invalid edit.
  const faces = object.review_issues?.some(issue => issue === "shape_3d" || issue === "height") ? []
    : annotation ? validAnnotation(annotation) ? annotationParts(annotation) : []
    : object.roof_parts ?? [];
  const originalParts = faces.map(face => ({
    ring: (face.ring_meters ?? face.ring ?? []).map(local),
    z: (face.ring_z ?? face.z ?? []).map(z => z + base),
  }));
  const joined = !review && !fit && !holes.length && object.source === "sam3-text-onnx" &&
    object.roof_geometry_source === "image-guided-prior" && !object.carried_from &&
    object.status === "candidate" && !object.geometry_reviewed && !object.roof_line_edits &&
    !object.review_issues?.length && !object.roof_feedback
    ? reconcileRoofSeam(ringMeters, originalParts) : undefined;
  const parts = joined ?? originalParts;
  const family = annotation?.roof_type ?? object.roof_type;
  const roofType = family === "hipped" || family === "gabled" || family === "mixed" ? family : "flat";
  const ridgeHeight = parts.reduce((peak, part) => Math.max(peak, ...part.z), eaveHeight);
  if (!Number.isFinite(ridgeHeight) || ridgeHeight > 150) return null;
  const building: Deep3DBuildingData = {
    height: ridgeHeight, eaveHeight, ridgeHeight, roofType, ridgeAngle: null, areaM2,
    levels: null, kind: "building", centroid: { lat, lon }, ringMeters, holesMeters,
    widthMeters: Math.max(...xs) - Math.min(...xs), depthMeters: Math.max(...ys) - Math.min(...ys),
    rooflineParts: parts,
  };
  return {
    outline: {
      type: "Polygon",
      coordinates: [ring, ...holes].map(r => [...r, r[0]].map(p => sceneLonLat(p, model))),
    },
    roof: {
      objectId, revision: review?.revision ?? 0, signature: model.model_signature,
      source: reviewed ? "reviewed" : edited ? "edited" : "detection",
      uncertain: !!joined || !parts.length || (fit?.uncertain ?? ("roof_form_uncertain" in object ? !!object.roof_form_uncertain : !reviewed)),
      reconciledSeam: !!joined,
      fitted: Boolean(fit),
      heightSource: object.model.height_source,
      photo: {
        scene: model.id, sha: model.image_sha256, width, height, provider: model.region?.provider ?? "unknown",
        pixelToMeters: [affine[0], affine[1], local([affine[2][0], affine[2][1]])],
      },
      building,
    },
  };
}

export async function readAddressSceneRoof(address: AddressIdentity, capture?: Capture | null) {
  let scene = capture?.scene, objectId = capture?.objectId;
  if (!capture) {
    // Only a unique, strong address assignment is eligible. Suggestions, shared
    // blocks and nearby pins remain review links, never someone's 3D roof.
    const file = path.join(process.cwd(), ENRICHMENT_ROOT, `${address.id}.json`);
    const doc = parseEnrichment(await readFile(file, "utf8"));
    if (doc?.address_id !== address.id || doc.full_address !== address.full_address ||
        doc.allocation?.status !== "matched" || doc.allocation.confidence !== "strong" ||
        doc.allocation.alternatives.length) return null;
    scene = doc.primary_roof?.scene_id ?? undefined;
    objectId = doc.primary_roof?.object_id ?? undefined;
  }
  if (!scene || !objectId) return null;
  const { model, review } = await readSceneSnapshot(scene);
  if (model.id !== scene) return null;
  const fitted = await readDisplayFit(model, review, objectId);
  return sceneRoofForAddress(address, objectId, model, review, capture, fitted);
}

export async function readDisplayFit(model: SceneModelSnapshot, review: SceneReview | null, objectId: string) {
  const target = (review ?? model).objects.find(o => o.id === objectId);
  if (target && !target.roof_annotation && !target.roof_parts?.length &&
      sha.test(model.model_signature) && /^[a-zA-Z0-9_-]{1,100}$/.test(model.id) && /^[a-zA-Z0-9_-]{1,100}$/.test(objectId) &&
      Number.isSafeInteger(review?.revision ?? 0)) {
    const file = path.join(process.cwd(), "data/roof-review-loop/address-surfaces-v1",
      model.id, model.model_signature, `${objectId}-${review?.revision ?? 0}.json`);
    return readFile(file, "utf8").then(source => JSON.parse(source) as unknown).catch(() => undefined);
  }
}
