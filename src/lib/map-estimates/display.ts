import * as THREE from "three";
import { pickSurvey, surveyMarks } from "./survey-marks";
import { loadCaptureBitmap } from "../studio-site";
import type { MeshBatch, MeshOutput, ModelHit } from "./mesh";
import { DEFAULT_DISPLAY, type LayerDisplay, type MapCapture } from "./types";

type Surface = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
type Layer = {
  mesh: Surface;
  depth?: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  lines?: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  batch: MeshBatch;
  marks?: ReturnType<typeof surveyMarks>;
};
type Texture = { request: AbortController; texture?: THREE.Texture };

// Only class-prior trees rooted at ground level get a comparison height.
// Derive each change from the original buffer so repeated switches are exact.
function treeHeights(mesh: Surface, batch: MeshBatch, historical: boolean) {
  if (batch.kind !== "tree" || mesh.userData.historical === historical || !batch.hits.some(h => h.info.vicmap)) return;
  const { geometry } = mesh;
  let start = 0;
  const position = geometry.getAttribute("position");
  for (const { end, info } of batch.hits) {
    if (info.vicmap && info.height) {
      const scale = historical ? info.vicmap.height / info.height : 1;
      for (let i = start*3; i < end*3; i++) {
        const j = batch.indices?.[i] ?? i;
        const root=info.ground ?? 0;
        position.setZ(j, root+(batch.positions[j*3+2]-root)*scale);
      }
    }
    start = end;
  }
  position.needsUpdate = true;
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  mesh.userData.historical = historical;
}

/** Draw spatial batches, with triangle ranges retained for picking.
 * Changing layer visibility never re-triangulates the neighbourhood. */
export class MapModels {
  readonly group = new THREE.Group();
  private layers: Layer[] = [];
  private textures = new Map<string, Texture>();
  private display = DEFAULT_DISPLAY;
  private concurrent = 0;
  private frustum = new THREE.Frustum();
  private ray = new THREE.Raycaster();
  private selection?: Surface;
  private roofBounds = new THREE.Vector4();
  private roofDepth = { value: 0 };

  constructor(private repaint: () => void) {}

  install(output: MeshOutput) {
    this.clear(new Set(output.batches.flatMap(b => b.photo ? [b.photo.sha] : [])));
    this.layers = output.batches.map(batch => {
      const { kind, role, positions, colors, normals, uv, edges } = batch;
      const geometry = new THREE.BufferGeometry();
      const adjustable = kind === "tree" && batch.hits.some(h => h.info.vicmap);
      geometry.setAttribute("position", new THREE.BufferAttribute(adjustable ? positions.slice() : positions, 3));
      geometry.setAttribute("normal", new THREE.BufferAttribute(adjustable ? normals.slice() : normals, 3));
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      if (batch.indices) geometry.setIndex(new THREE.BufferAttribute(batch.indices, 1));
      if (uv.length) geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      const material = new THREE.MeshStandardMaterial({
        side: THREE.DoubleSide, vertexColors: true, roughness: .91,
        transparent: role === "crown" || role === "outline", flatShading: role !== "crown",
        depthWrite: role !== "outline",
        polygonOffset: !!edges, polygonOffsetUnits: 1, polygonOffsetFactor: 1,
      });
      material.forceSinglePass = true;
      if (role === "crown") {
        // Local +Z is geographic up in both the map and Studio, even when
        // the Studio camera orbits. Fade the overhead photo on steep sides.
        material.onBeforeCompile = shader => {
          shader.uniforms.roofBounds = { value: this.roofBounds };
          shader.uniforms.roofDepth = this.roofDepth;
          const varying = "varying vec2 clipXY; varying vec3 crownNormal;\n";
          shader.vertexShader = varying + shader.vertexShader
            .replace("#include <project_vertex>", "#include <project_vertex>\nclipXY = gl_Position.xy; crownNormal = normal;");
          shader.fragmentShader = varying + "uniform vec4 roofBounds; uniform float roofDepth;\n" +
            shader.fragmentShader.replace("#include <map_fragment>", "").replace("#include <color_fragment>", `
              vec3 foliage = vColor.rgb;
              #ifdef USE_MAP
                float facingUp = smoothstep(0.22, 0.86, normalize(crownNormal).z);
                foliage = mix(foliage, texture2D(map, vMapUv).rgb, facingUp * 0.92);
              #endif
              diffuseColor.rgb *= foliage;
              vec2 offset = (clipXY * gl_FragCoord.w - roofBounds.xy) * roofBounds.zw;
              float overRoof = 1.0 - smoothstep(0.7, 1.3, length(offset));
              float inFront = smoothstep(1.05, 1.45, roofDepth * gl_FragCoord.w);
              diffuseColor.a *= 1.0 - 0.8 * overRoof * inFront;
            `);
        };
      }
      const mesh = new THREE.Mesh(geometry, material);
      if (role === "selection") {
        this.selection = mesh;
        geometry.computeBoundingBox();
        geometry.computeBoundingSphere();
      }
      mesh.castShadow = role !== "marker" && role !== "outline" && (role !== "object" || ["car", "chimney", "solar_panel", "roof_fixture"].includes(kind));
      mesh.receiveShadow = role !== "marker";
      if (role === "marker") material.emissive.setHex(0xbc6b05);
      mesh.name = kind + "/" + role;
      mesh.userData.hits = batch.hits;
      mesh.userData.historical = false;
      this.group.add(mesh);
      let depth: Layer["depth"];
      if (role === "crown") {
        // Draw only the nearest translucent skin. Unsorted interior faces
        // would make the opacity slider depend on triangulation and bearing.
        depth = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, colorWrite: false }));
        depth.renderOrder = 5;
        depth.name = "tree/depth";
        this.group.add(depth);
      }
      let lines: Layer["lines"];
      if (edges?.length) {
        const wire = new THREE.BufferGeometry();
        wire.setAttribute("position", new THREE.BufferAttribute(edges, 3));
        const selected = role === "selection", solar = kind === "solar_panel", outline = role === "outline";
        lines = new THREE.LineSegments(wire, new THREE.LineBasicMaterial({
          color: selected ? 0xe3fff3 : solar ? 0xb6daef : outline && kind === "tree" ? 0x258465 : 0x223645, transparent: true,
          opacity: selected ? .95 : solar || outline ? .75 : .34, depthWrite: false,
        }));
        lines.name = kind + "/edges";
        this.group.add(lines);
      }
      const marks = role === "marker" ? surveyMarks(batch) : undefined;
      if (marks) mesh.add(marks);
      return { mesh, batch, lines, depth, marks };
    });
    this.setDisplay(this.display);
  }

  setDisplay(display: LayerDisplay, studioPhoto?: THREE.Texture | null) {
    this.display = display;
    for (const { mesh, batch, lines, depth } of this.layers) {
      treeHeights(mesh, batch, display.historicalHeights);
      mesh.visible = display.kinds.includes(batch.kind);
      if (depth) depth.visible = mesh.visible;
      if (lines) lines.visible = mesh.visible && (display.edges || batch.role === "outline");
      if (batch.role === "crown") mesh.material.opacity = display.canopyOpacity / 100;
      if (batch.role === "outline") mesh.material.opacity = batch.kind === "tree" ? display.canopyOpacity / 225 : .35;
      const projected = batch.role === "crown" ? display.treePhotos : display.texture;
      const texture = !projected ? null : batch.photo ? this.textures.get(batch.photo.sha)?.texture
        : batch.role === "crown" ? studioPhoto : null;
      const material = mesh.material;
      if (material.map !== (texture ?? null)) {
        material.map = texture ?? null;
        material.vertexColors = batch.role === "crown" || !texture;
        material.needsUpdate = true;
      }
    }
    this.repaint();
  }

  private loadTexture(photo: MapCapture) {
    const entry: Texture = { request: new AbortController() };
    this.textures.set(photo.sha, entry);
    this.concurrent++;
    void loadCaptureBitmap(photo, entry.request.signal).then(bitmap => {
      if (!bitmap) return;
      if (entry.request.signal.aborted) { bitmap.close(); return; }
      const texture = new THREE.Texture(bitmap);
      texture.flipY = false;
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = 4;
      texture.needsUpdate = true;
      entry.texture = texture;
      this.setDisplay(this.display);
    }).catch(() => {
      // Missing photo or hash mismatch keeps the shaded roof and its edges.
    }).finally(() => { this.concurrent--; this.repaint(); });
  }

  beforeRender(projection: THREE.Matrix4) {
    this.roofDepth.value = 0;
    const roof = this.selection?.visible && this.display.fadeForeground && this.selection.geometry;
    if (roof && roof.boundingBox && roof.boundingSphere) {
      const { x, y, z } = roof.boundingSphere.center;
      const centre = new THREE.Vector4(x, y, z, 1).applyMatrix4(projection);
      if (centre.w > 0) {
        const { min, max } = roof.boundingBox.clone().applyMatrix4(projection);
        this.roofBounds.set((min.x+max.x)/2, (min.y+max.y)/2,
          2/Math.max(.001, max.x-min.x), 2/Math.max(.001, max.y-min.y));
        this.roofDepth.value = centre.w;
      }
    }
    if ((!this.display.texture && !this.display.treePhotos) || this.concurrent >= 2) return;
    this.frustum.setFromProjectionMatrix(projection);
    for (const { mesh, batch: { photo, role } } of this.layers) {
      if (!mesh.visible || !(role === "crown" ? this.display.treePhotos : this.display.texture)) continue;
      if (photo && !this.textures.has(photo.sha) && this.frustum.intersectsObject(mesh)) this.loadTexture(photo);
      if (this.concurrent >= 2) break;
    }
  }

  /** MapLibre supplies a combined world-to-clip transform. Invert it at two
   * depths to cast from the pointer through the tilted model, not its shadow. */
  pick(projection: THREE.Matrix4, x: number, y: number, viewport?: { clientWidth: number; clientHeight: number }):
    (ModelHit & { point: THREE.Vector3 }) | undefined {
    if (viewport) {
      const layer = this.layers.find(l => l.marks && l.mesh.visible);
      const target = layer && pickSurvey(layer.batch,projection,x,y,viewport);
      if (target) return target;
    }
    const inverse = projection.clone().invert();
    const near = new THREE.Vector3(x, y, -1).applyMatrix4(inverse);
    const direction = new THREE.Vector3(x, y, 1).applyMatrix4(inverse).sub(near).normalize();
    this.ray.set(near, direction);
    const hits = this.ray.intersectObjects(this.layers.map(l => l.mesh).filter(m => m.visible), false);
    let first = hits[0];
    if (first?.object.name === "tree/crown" && this.roofDepth.value > 0) {
      const selected = hits.find(hit => hit.object === this.selection);
      if (selected && first.distance < selected.distance * .8) first = selected;
    }
    if (first?.faceIndex == null) return;
    const index = first.faceIndex;
    const info = (first.object.userData.hits as MeshBatch["hits"]).find(hit => index < hit.end)?.info;
    if (info) return { ...info, point: first.point };
  }

  clear(keep = new Set<string>()) {
    for (const { mesh, lines, depth, marks } of this.layers) {
      marks?.geometry.dispose();
      marks?.material.dispose();
      mesh.geometry.dispose();
      mesh.material.dispose();
      depth?.material.dispose();
      lines?.geometry.dispose();
      lines?.material.dispose();
    }
    this.layers = [];
    this.selection = undefined;
    this.roofDepth.value = 0;
    this.group.clear();
    for (const [sha, entry] of this.textures) {
      if (keep.has(sha)) continue;
      entry.request.abort();
      entry.texture?.dispose();
      if (entry.texture) (entry.texture.image as ImageBitmap).close();
      this.textures.delete(sha);
    }
  }
}
