import { pointInRoof } from "../roof-annotations";
import { localGround, type Ground } from "../elevation";
import type { StudioGround } from "../studio-terrain";
import type { Deep3DBuildingData } from "../deep-3d-model";
import { type buildingSurface, overlapArea, planArea } from "../roof-surface";
import type { ScenePoint } from "../scene-types";
import { registration, studioUV, type Site, type StudioFrame } from "../studio-site";
import { Footprints } from "./coverage";
import { meshBatches } from "./mesh";
import { placeRoof, planObjects, type PlannedRoof } from "./plan";
import type { MapObject, Neighbourhood, SurveyMarker } from "./types";

/** Use the map's registered detections, expressed in the active Studio frame.
 * Keep complete crowns belonging to the selected evidence even when their
 * centres are just outside the lot. A nearby tree alone is never a match. */
export function siteObjects(frame: StudioFrame, outlines: Site["outlines"], data?: Neighbourhood | null) {
  const objects: MapObject[] = [];
  if (!data || !outlines) return objects;
  const { lon, lat, width } = frame;
  const { scale, dx, dy } = registration(data.origin, lon, lat);
  const project = ([x,y]: ScenePoint): ScenePoint => [x * scale + dx, y * scale + dy];
  const crowns = new Set(outlines.features.filter(f => f.properties?.role === "canopy")
    .map(f => f.properties?.scene + "/" + f.properties?.id));
  const [lot, ...voids] = frame.parcel;
  const share = lot && overlapArea(lot, voids);
  for (const object of data.objects) {
    if (object.footprintOnly && !object.canopyPatch) continue;
    const tree = object.kind === "tree";
    if (tree && !crowns.has(object.scene + "/" + object.id)) continue;
    const ring = object.ring.map(project);
    if (!ring.every(([x,y]) => Math.abs(x) < width/2 && Math.abs(y) < width/2)) continue;
    const holes = object.holes.map(h => h.map(project));
    if (!tree) {
      // A surface crossing the road or a neighbouring driveway isn't good
      // evidence for this lot. Require a majority of its area on the parcel.
      if (!share || share(ring, holes) <= planArea(ring, holes) / 2) continue;
    }
    objects.push({ ...object, ring, holes });
  }
  return objects;
}

/** Reproject historical points independently. Only show markers in
 * the displayed parcel, excluding holes and positions outside the frame. */
export function siteSurvey(frame: StudioFrame, data?: Neighbourhood | null): SurveyMarker[] {
  const [lot, ...holes] = frame.parcel;
  if (!lot || !data?.survey?.length) return [];
  const { scale, dx, dy } = registration(data.origin, frame.lon, frame.lat);
  const markers: SurveyMarker[] = [];
  for (const marker of data.survey) {
    const [x,y] = marker.xy;
    const xy: ScenePoint = [x * scale + dx, y * scale + dy];
    if (xy.every(v => Math.abs(v) < frame.width/2) && pointInRoof(xy,lot,holes,0)) {
      markers.push({ ...marker, xy });
    }
  }
  return markers;
}

export function siteMeshes(frame: StudioFrame, objects: MapObject[], building: Deep3DBuildingData | null,
  surface: ReturnType<typeof buildingSurface> | null, terrain?:StudioGround | null, survey?: SurveyMarker[]) {
  if (!objects.length && !survey?.length) return null;
  const origin = { lon: frame.lon, lat: frame.lat };
  const supports = new Footprints<PlannedRoof>();
  if (building && surface) {
    supports.add({ ...placeRoof(building,origin,surface), selected: true, source: "Studio" });
  }
  const planned = planObjects(objects, supports);
  let ground:Ground | undefined;
  if (terrain) {
    const sample=localGround(terrain.grid,origin);
    ground=(x,y)=>{
      const z=sample(x,y);
      return z==null ? null : z-terrain.datum;
    };
  }
  const output = meshBatches({ origin, roofs: [], objects: planned },undefined,undefined,ground,survey);
  for (const batch of output.batches) {
    if (batch.role === "crown") batch.uv = studioUV(batch.positions, frame.width);
  }
  return output;
}
