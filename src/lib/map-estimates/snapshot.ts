import { readSceneSnapshot, scenePath } from "../scene-store";
import { snapshotVersion } from "../scene-summary-cache";
import type { SceneModelSnapshot, SceneObject, SceneReview } from "../scene-types";

type MapSnapshot = { model: SceneModelSnapshot & { owned_object_ids?: string[] }; review: SceneReview | null };
const cache = new Map<string, { version: string; value: Promise<MapSnapshot> }>();

// Keep just the geometry and the evidence used by the same checks as Studio.
// Review history, proposal diagnostics and alternative fits can dwarf the mesh.
function geometry(o: SceneObject): SceneObject {
  const { id, kind, label, ring, holes, model, status, geometry_reviewed, visibility, source, score, parent_id,
    address_id, structure_kind, clipped_by_frame, review_issues, roof_type, roof_feedback, roof_geometry_source,
    roof_line_edits, roof_annotation, roof_parts, carried_from } = o;
  return { id, kind, label, ring, holes, model, status, geometry_reviewed, visibility, source, score, parent_id,
    address_id, structure_kind, clipped_by_frame, review_issues, roof_type, roof_feedback, roof_geometry_source,
    roof_line_edits, roof_annotation, roof_parts: roof_annotation ? undefined : roof_parts, carried_from,
    ...("roof_form_uncertain" in o ? { roof_form_uncertain: o.roof_form_uncertain } : {}) };
}

async function load(id: string): Promise<MapSnapshot> {
  const { model, review }: MapSnapshot = await readSceneSnapshot(id);
  const { schema_version, address_id, cohort, region, title, centroid, image_sha256, image_width, image_height,
    pixel_to_meters, meters_to_pixel, model_signature, scans, height_note, owned_object_ids } = model;
  return {
    model: { id: model.id, schema_version, address_id, cohort, region, title, centroid, image_sha256, image_width,
      image_height, pixel_to_meters, meters_to_pixel, model_signature, scans, height_note, owned_object_ids,
      groups: [], objects: model.objects.map(geometry) },
    review: review && { revision: review.revision, model_signature: review.model_signature,
      reviewed_classes: review.reviewed_classes, groups: [], objects: review.objects.map(geometry) },
  };
}

/** Overlapping pans share the read, never a decision about which objects to
 * keep. Recheck both files on every use, including atomic review replacements. */
export async function mapSnapshot(id: string) {
  const directory = scenePath(id);
  const version = await snapshotVersion(directory);
  const entry = cache.get(directory);
  cache.delete(directory);
  if (entry?.version === version) {
    cache.set(directory, entry);
    return entry.value;
  }
  const value = load(id).then(async snapshot => {
    if (version !== await snapshotVersion(directory)) throw new Error("Scene changed during read");
    return snapshot;
  }).catch(error => {
    if (cache.get(directory)?.value === value) cache.delete(directory);
    throw error;
  });
  if (cache.size >= 24) cache.delete(cache.keys().next().value!);
  cache.set(directory, { version, value });
  return value;
}
