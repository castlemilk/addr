import * as THREE from "three";
import type { AddressRoofRecord } from "../address-roofs";
import type { SelectedRoof } from "../property-roof";
import { buildWallStrip, roofColorFor, triangulateFootprint } from "../roof-geometry";
import { planArea } from "../roof-surface";
import { carSurfaces } from "../scene-car";
import { isPavedSurface, pavedSurface } from "../scene-surface";
import { treeSurfaces } from "../scene-tree";
import { foundation, localGround, type Ground, type GroundGrid } from "../elevation";
import { registeredPhoto } from "../studio-site";
import { planModels, type ModelPlan, type PlannedObject } from "./plan";
import { extent } from "./coverage";
import type { AddressPin, Footprint, MapCapture, MapKind, MapObject, Neighbourhood, Origin, SurveyMarker } from "./types";

export type ModelHit = {
  kind: MapKind; id?: string; scene?: string; address?: number; pin?: AddressPin; selected?: boolean;
  ground?:number;
  source: string; area: number; height?: number; elevation?: number; tilt?: number;
  footprintOnly?: boolean; form?: string; roofPatch?: boolean;
  defaultHeight?: boolean; surface?: number; uncertain?: boolean;
  vicmap?: MapObject["vicmap"];
  canopyPatch?: boolean;
  patchHeights?: MapObject["patchHeights"];
  survey?: SurveyMarker;
};
type Role = "roof" | "selection" | "wall" | "crown" | "trunk" | "object" | "outline" | "marker";
type Batch = {
  kind: MapKind; role: Role; photo?: MapCapture;
  hits: { end: number; info: ModelHit }[];
};
type Draft = Batch & { positions: number[]; colors: number[]; uv: number[] };
export type MeshBatch = Batch & {
  positions: Float32Array; colors: Float32Array; uv: Float32Array; normals: Float32Array; edges?: Float32Array;
  indices?: Uint32Array;
};
export type MeshInput = {
  origin: Origin; data: Neighbourhood | null; selected: SelectedRoof | null;
  terrain?:GroundGrid | null;
  records: AddressRoofRecord[]; experimental: boolean; coverage: number[][][][];
};
export type MeshOutput = {
  origin: Origin; footprints: Footprint[]; batches: MeshBatch[]; counts: Partial<Record<MapKind, number>>;
};

function contains([x, y]: number[], ring: number[][]) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [a, b] = ring[i], [c, d] = ring[j];
    if ((b > y) !== (d > y) && x < (c - a) * (y - b) / (d - b) + a) inside = !inside;
  }
  return inside;
}

export function withinCoverage(lon: number, lat: number, coverage: number[][][][]) {
  return coverage.some(([shell, ...holes]) =>
    contains([lon, lat], shell) && !holes.some(h => contains([lon, lat], h)));
}

/** Invert the capture's full affine. ImageBitmap origin is top-left. Never
 * stretch an edge pixel onto a neighbouring parcel outside the photograph. */
export function roofUV(vertices: number[], photo: MapCapture) {
  const [[a, b], [c, d], [e, f]] = photo.pixelToMeters, det = a * d - b * c;
  if (Math.abs(det) < 1e-10) return null;
  const uv: number[] = [];
  for (let i = 0; i < vertices.length; i += 3) {
    const x = vertices[i] - e, y = vertices[i + 1] - f;
    const u = (x * d - y * c) / det / photo.width, v = (y * a - x * b) / det / photo.height;
    if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return null;
    uv.push(u, v);
  }
  return uv;
}

function finish(draft: Draft): MeshBatch {
  const { positions, colors, uv: coordinates, ...batch } = draft;
  let uv = coordinates;
  const geometry = new THREE.BufferGeometry();
  let indices: Uint32Array | undefined;
  if (batch.role === "crown") {
    // Share normals over adjacent facets. Weld only coincident positions,
    // including height, so gaps and the underside stay distinct.
    indices = new Uint32Array(positions.length / 3);
    const points = new Map<string, number>();
    let hit = 0, count = 0;
    for (let i = 0; i < positions.length; i += 3) {
      // Coincident edges between two trees must remain independently adjustable.
      if (i === batch.hits[hit].end * 9) { hit++; points.clear(); }
      const key = Math.round(positions[i] * 1e5) + "," + Math.round(positions[i+1] * 1e5) + "," + Math.round(positions[i+2] * 1e5);
      let index = points.get(key);
      if (index === undefined) {
        index = count++;
        points.set(key, index);
        for (let j = 0; j < 3; j++) {
          positions[index * 3 + j] = positions[i + j];
          colors[index * 3 + j] = colors[i + j];
        }
      }
      indices[i / 3] = index;
    }
    positions.length = colors.length = count * 3;
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    if (batch.photo) {
      const coords = roofUV(positions, batch.photo);
      if (coords) uv = coords;
      else batch.photo = undefined;
    }
  }
  const xy = new Float32Array(positions);
  geometry.setAttribute("position", new THREE.BufferAttribute(xy, 3));
  geometry.computeVertexNormals();
  const normals = geometry.getAttribute("normal").array as Float32Array;
  const drawEdges = batch.role === "roof" || batch.role === "selection" || batch.role === "outline" || batch.kind === "solar_panel";
  const edges = drawEdges ? new THREE.EdgesGeometry(geometry, 4).getAttribute("position").array as Float32Array : undefined;
  return { ...batch, positions: xy, colors: new Float32Array(colors), uv: new Float32Array(uv), normals, edges, indices };
}

const PALETTE = [0x897970, 0x647685, 0x78858b, 0x927261, 0x6b7779];
export function roofColour(lon: number, lat: number) {
  return PALETTE[Math.abs(Math.round(lon * 1e5) * 7 + Math.round(lat * 1e5) * 13) % PALETTE.length];
}

function flat(object: Footprint, height: number) {
  const { points, triangles } = triangulateFootprint(object.ring, object.holes);
  const vertices: number[] = [];
  for (const face of triangles) for (const i of face) vertices.push(...points[i], height);
  return vertices;
}

function appendObject(object: PlannedObject, add: (role: Role, positions: number[], color: number, anchor?:[number,number]) => void) {
  const { kind, ring, holes, model } = object;
  const color = /^#[0-9a-f]{6}$/i.test(model.color) ? parseInt(model.color.slice(1), 16) : 0x719598;
  if (object.footprintOnly) {
    add("outline", flat(object, model.base_m + .025), color);
  } else if (object.mounted) {
    add("object", object.mounted, kind === "solar_panel" && !object.possibleFixture ? 0x244d78 : color);
  } else if (kind === "tree") {
    // Keep every measured edge. Only interior tessellation is reduced for
    // the moving map, where an entire neighbourhood shares the GPU.
    const tree = treeSurfaces(ring, model, holes, "map");
    if (!tree) return;
    const foliage = new THREE.Color(color).lerp(new THREE.Color(0x438060), .62);
    add("crown", tree.positions, foliage.getHex(),tree.anchor);
    const trunk = new THREE.CylinderGeometry(tree.trunk_radius * .62, tree.trunk_radius, tree.trunk_height, 8);
    trunk.rotateX(Math.PI / 2).translate(...tree.anchor, model.base_m + tree.trunk_height / 2);
    add("trunk", Array.from(trunk.toNonIndexed().getAttribute("position").array), 0x705439,tree.anchor);
  } else if (isPavedSurface(kind)) {
    add("object", pavedSurface(ring, model, holes).positions, color);
  } else {
    const car = kind === "car" ? carSurfaces(ring, model) : null;
    const top = model.base_m + (car?.body_height ?? Math.max(.025, model.height_m));
    const body = flat(object, top);
    for (const boundary of [ring, ...holes]) body.push(...buildWallStrip(boundary, model.base_m, top));
    add("object", body, kind === "pool" ? 0x27b7ce : kind === "water" ? 0x4998bd : color);
    if (car) {
      add("object", car.roof, color);
      add("object", car.glass, 0x293b47);
    }
  }
}

// A small overhead diamond and a narrow ruler. The diamond tip is at
// the historical height, and the lower end is at the local terrain sample.
// Neither the width nor the stem represents canopy or trunk geometry.
function heightMarker({ xy: [x,y], height }: SurveyMarker) {
  const vertices: number[] = [];
  const tip = Math.min(.55, height * .25);
  const diamond = [[1,0],[0,1],[-1,0],[0,-1]];
  const at = (i: number, radius: number, z: number) => {
    const [a,b] = diamond[i % 4];
    return [x + radius * a, y + radius * b, z];
  };
  for (let i=0; i<4; i++) {
    const a = at(i,tip,height-tip), b = at(i+1,tip,height-tip);
    vertices.push(...a,...b,x,y,height, ...b,...a,x,y,height-2*tip);
    const base = at(i,.065,0), next = at(i+1,.065,0);
    const upper = at(i,.065,height-tip), other = at(i+1,.065,height-tip);
    vertices.push(...base,...next,...upper, ...next,...other,...upper);
  }
  return vertices;
}

export function buildMapMeshes({ origin, data, selected, records, experimental, coverage, terrain }: MeshInput): MeshOutput {
  const plan = planModels(origin, data, selected, records, experimental, (x, y) => withinCoverage(x, y, coverage));
  const selectedPhoto = selected?.aerial && registeredPhoto(selected.aerial, origin.lon, origin.lat);
  return meshBatches(plan, data?.captures, selectedPhoto,terrain ? localGround(terrain,origin) : undefined, data?.survey);
}

export function meshBatches(plan: Pick<ModelPlan, "origin" | "roofs" | "objects">,
  captures?: MapCapture[], selectedPhoto?: MapCapture, ground?:Ground, survey?: SurveyMarker[]): MeshOutput {
  const { origin } = plan;
  const drafts = new Map<string, Draft>(), photos = new Map(captures?.map(p => [p.scene, p]));
  const counts: MeshOutput["counts"] = {};
  function add(info: ModelHit, role: Role, positions: number[], hex: number,
    capture?: MapCapture, cell?: string, floor?:number, drape=false) {
    if (!positions.length || !positions.every(Number.isFinite)) return;
    const uv = role !== "crown" && capture && roofUV(positions, capture);
    const photo = uv || role === "crown" ? capture : undefined;
    const key = [info.kind, role, photo?.sha, cell].join("/");
    let batch = drafts.get(key);
    if (!batch) {
      batch = { kind: info.kind, role, photo, hits: [], positions: [], colors: [], uv: [] };
      drafts.set(key, batch);
    }
    const color = new THREE.Color(hex);
    for (let j = 0; j < positions.length; j += 3) {
      const z = positions[j + 2];
      // The crown shoulder is darker than its sunlit top.
      const light = role === "crown" ? .5 + 1.4 * Math.min(1, z / (info.height || 1)) : 1;
      const x=positions[j], y=positions[j+1];
      const offset=(drape && ground ? ground(x,y) : undefined) ?? info.ground ?? 0;
      batch.positions.push(x,y,floor!=null && z<=0 ? floor : z+offset);
      batch.colors.push(color.r * light, color.g * light, color.b * light);
      if (uv) batch.uv.push(uv[j / 3 * 2], uv[j / 3 * 2 + 1]);
    }
    batch.hits.push({ end: batch.positions.length / 9, info });
  }

  for (const b of plan.roofs) {
    const { building, scene, id, selected, source, address, area } = b;
    const { lat, lon } = building.centroid;
    const info: ModelHit = { kind: "building", scene, id, selected, source, address, pin: b.pin, area, height: b.peak,
      form: b.registered ? building.roofType : undefined, surface: b.registered ? b.surface : undefined,
      defaultHeight: b.defaultHeight, uncertain: b.uncertain };
    const pad=ground && foundation(ground,b.ring,building.eaveHeight);
    if (ground && !pad) continue;
    if (pad) info.ground=pad.base;
    const color = roofColorFor(building.roofMaterial, selected ? 0xf4c21c : roofColour(lon, lat));
    add(info, selected ? "selection" : "roof", b.roof, color, selected ? selectedPhoto : scene ? photos.get(scene) : undefined);
    add(info, "wall", b.wall, selected ? 0xe8e6db : 0xd5d8d5,undefined,undefined,pad ? pad.min-.2 : undefined);
    if (selected || scene) counts.building = (counts.building ?? 0) + 1;
  }
  for (const o of plan.objects) {
    const { scene, id, reviewed, footprintOnly, model, elevation, tilt } = o;
    const kind = o.possibleFixture ? "roof_fixture" : o.kind;
    const info: ModelHit = { kind, scene, id, footprintOnly, tilt, elevation, roofPatch: o.roofPatch,
      source: reviewed ? "Reviewed outline" : "Aerial estimate",
      area: planArea(o.ring, o.holes), height: footprintOnly ? undefined : model.height_m,
      defaultHeight: !model.height_verified && model.height_source === "class-prior", vicmap: o.vicmap,
      canopyPatch: o.canopyPatch, patchHeights:o.patchHeights };
    let drew = false;
    const centre=extent(o);
    const pad=o.support && ground ? foundation(ground,o.support.ring,o.support.building.eaveHeight) : null;
    if (ground && o.support && !pad) continue;
    appendObject(o, (role, positions, color, anchor) => {
      if (ground) {
        // The trunk and crown share the actual trunk anchor. A solar array
        // shares its supporting roof's datum even if everything else is hidden.
        const root=pad?.base ?? (anchor ? ground(...anchor) : ground(centre.x,centre.y));
        if (root==null) return;
        info.ground=root;
      }
      if (role === "crown") {
        // Keep each crown whole. Small geographic batches let Three cull
        // distant foliage during a close inspection and a pointer hit test.
        const { x, y } = extent(o);
        add(info, role, positions, color, photos.get(scene), [Math.floor(x/32), Math.floor(y/32)].join(","));
      } else {
        const drape=!!ground && !o.mounted && (isPavedSurface(o.kind) || o.kind==="car" || o.kind==="vegetation" || !!footprintOnly);
        add(info,role,positions,color,undefined,undefined,undefined,drape);
      }
      if (positions.length) drew = true;
    });
    if (drew) counts[kind] = (counts[kind] ?? 0) + 1;
  }
  for (const marker of survey ?? []) {
    const base = ground ? ground(...marker.xy) : 0;
    if (base == null || !Number.isFinite(base)) continue;
    add({ kind:"tree_survey", survey:marker, source:"Vicmap Tree Urban", area:0, ground:base },
      "marker", heightMarker(marker), 0xffb93e);
    counts.tree_survey = (counts.tree_survey ?? 0) + 1;
  }
  return { origin, footprints: plan.roofs.map(({ ring, holes }) => ({ ring, holes })),
    batches: Array.from(drafts.values(), finish), counts };
}
