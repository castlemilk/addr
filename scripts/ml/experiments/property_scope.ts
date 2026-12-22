/** Replay the scene editor's old and new lot filters over the same frozen parcel observations. */
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { EYES_INDEX, LOT_TAGS_VERSION, parseSceneLotAddress, parseSceneLotEntry } from "../../../src/lib/queues";
import { lotScopeAllows, resolveLotAnchor } from "../../../src/lib/scene-queue";

const db = new DatabaseSync(EYES_INDEX, { readOnly: true });
const scenes = db.prepare("SELECT DISTINCT scene_id FROM object_quality WHERE version = ? ORDER BY scene_id").all(LOT_TAGS_VERSION);
const query = db.prepare("SELECT object_id, model_signature, payload FROM object_quality WHERE version = ? AND scene_id = ? ORDER BY object_id, model_signature");
const tally = () => ({ measured: 0, dominant_only: 0, any_measured_overlap: 0, unresolved_stack_visible: 0 });
const totals = tally();
const byKind: Record<string, ReturnType<typeof tally>> = {};
const included = [];
const excluded = { no_current_tags: 0, no_address_lot: 0, unresolved_observations: 0, unusable_scene: 0 };
const index = { scene_versions_checked: scenes.length, current_observations: 0, measured: 0, multiple_footprints: 0, stacked: 0 };
for (const { scene_id } of scenes) {
  const scene = String(scene_id);
  let snapshot;
  try {
    snapshot = JSON.parse(readFileSync(`data/scenes/${scene}/latest.json`, "utf8"));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    excluded.unusable_scene++;
    continue;
  }
  const rows = query.all(LOT_TAGS_VERSION, scene).filter(row => row.model_signature === snapshot.model_signature);
  const sceneRow = rows.find(row => row.object_id === "_scene");
  const doc = sceneRow ? JSON.parse(String(sceneRow.payload)) : null;
  const address = parseSceneLotAddress(doc);
  const anchor = resolveLotAnchor(address, null, null, null);
  const eligible = !!anchor && address?.lot != null && address.lot !== "";
  if (!doc) excluded.no_current_tags++;
  else if (!eligible) excluded.no_address_lot++;
  const counts = tally();
  for (const row of rows) {
    if (row.object_id === "_scene") continue;
    const raw = JSON.parse(String(row.payload));
    if (["rejected", "superseded"].includes(raw.tag?.status)) continue;
    const part = parseSceneLotEntry(raw);
    index.current_observations++;
    if (!part?.dominant) {
      if (eligible) excluded.unresolved_observations++;
      continue;
    }
    index.measured++;
    if (part.lots.length > 1) index.multiple_footprints++;
    if (part.lots.some(p => (p.stacked_lots?.length ?? 0) > 1)) index.stacked++;
    if (!eligible) continue;
    const dominantOnly = lotScopeAllows({ dominant: part.dominant }, anchor, "lot");
    // The earlier index names the lead parcel. Only explicit plan/lot pairs count as observed matches.
    const qualified = { ...part, lots: part.lots.map(p => ({ ...p, stacked_lots: undefined })) };
    const measured = lotScopeAllows(qualified, anchor, "lot");
    const retained = lotScopeAllows(part, anchor, "lot");
    const kind = String(raw.tag.kind);
    for (const counter of [counts, totals, (byKind[kind] ??= tally())]) {
      counter.measured++;
      counter.dominant_only += Number(dominantOnly);
      counter.any_measured_overlap += Number(measured);
      counter.unresolved_stack_visible += Number(retained && !measured);
    }
  }
  if (eligible) included.push({ scene, address, model_signature: snapshot.model_signature, parcels_sha256: doc.parcels_sha256,
    registration: doc.scene.registration, unit_site: doc.scene.unit_site, ...counts });
}
db.close();
console.log(JSON.stringify({ index, excluded, totals, by_kind: byKind, address_scenes: included,
  measure: "Retrieval of existing parcel intersections in current scene snapshots. Separate captures can show the same physical object." }, null, 2));
