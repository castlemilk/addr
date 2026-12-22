import {
  MercatorCoordinate, type CustomLayerInterface, type CustomRenderMethodInput, type Map as MapLibreMap,
} from "maplibre-gl";
import * as THREE from "three";
import type { AddressRoofRecord } from "./address-roofs";
import { Footprints } from "./map-estimates/coverage";
import { MapModels } from "./map-estimates/display";
import { MapLighting } from "./map-estimates/lighting";
import { buildMapMeshes, roofColour, withinCoverage, type MeshInput, type MeshOutput } from "./map-estimates/mesh";
import { DEFAULT_DISPLAY, type Footprint, type LayerDisplay, type Neighbourhood } from "./map-estimates/types";
import type { SelectedRoof } from "./property-roof";
import { buildRoofSections } from "./roof-geometry";
import type { ScenePoint } from "./scene-types";
import { foundation, localGround, type GroundGrid } from "./elevation";
import { registration } from "./studio-site";

const MAX_BUILDINGS = 1500;
const WORLD = 40075016.686;
function numeric(value: unknown, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export type MeshStatus = { data: Neighbourhood | null; counts: MeshOutput["counts"]; failed?: boolean };

/** A single depth buffer and geographic origin for Studio roofs, aerial
 * estimates and fallback tiles. Panning never rebuilds the detailed meshes. */
export class RealRoofLayer implements CustomLayerInterface {
  id = "real-roof-3d";
  type = "custom" as const;
  renderingMode = "3d" as const;

  private map: MapLibreMap | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private camera = new THREE.Camera();
  private scene = new THREE.Scene();
  private tiles = new THREE.Group();
  private models = new MapModels(() => this.map?.triggerRepaint());
  private lighting?: MapLighting;
  private anchorMerc = MercatorCoordinate.fromLngLat([0, 0]);
  private meterScale = 1;
  private pendingRebuild: number | null = null;
  private addressRecords: AddressRoofRecord[] = [];
  private rooflinesEnabled = false;
  private selected: SelectedRoof | null = null;
  private terrain:GroundGrid | null = null;
  private installedGround:GroundGrid | null = null;
  private sceneCoverage: number[][][][] = [];
  private data: Neighbourhood | null = null;
  private display = DEFAULT_DISPLAY;
  private version = 0;
  private sent = -1;
  private computing = false;
  private worker: Worker | null = null;
  private output: MeshOutput | null = null;
  private installed: MeshOutput | null = null;
  private masks = new Footprints<Footprint>();
  private failed = false;
  public isVisible = true;
  public onModels?: (status: MeshStatus) => void;

  setTerrain(grid:GroundGrid | null) {
    if (this.terrain===grid) return;
    this.terrain=grid;
    this.invalidate();
  }

  setSelection(selection: SelectedRoof | null) {
    if (selection === this.selected) return;
    this.selected = selection;
    this.invalidate();
  }

  setNeighbourhood(data: Neighbourhood | null) {
    if (this.data === data) return;
    const old = this.data?.origin;
    const nearby = !!(data && old && Math.hypot((old.lon - data.origin.lon) * Math.cos(old.lat * Math.PI / 180),
      old.lat - data.origin.lat) * WORLD / 360 < 90);
    this.data = data;
    this.invalidate(nearby);
  }

  setDisplay(display: LayerDisplay) {
    const { sun, kinds } = this.display;
    if (display.sun.shadows !== sun.shadows || display.sun.azimuth !== sun.azimuth ||
        display.sun.elevation !== sun.elevation || display.kinds.join() !== kinds.join() ||
        display.historicalHeights !== this.display.historicalHeights) {
      this.lighting?.update(display);
    }
    this.display = display;
    this.tiles.visible = display.kinds.includes("building");
    this.models.setDisplay(display);
  }

  setSceneCoverage(polygons: number[][][][]) {
    if (this.sceneCoverage === polygons || (!this.sceneCoverage.length && !polygons.length)) return;
    this.sceneCoverage = polygons;
    this.invalidate();
  }

  setAddressRecords(records: AddressRoofRecord[]) {
    if (records === this.addressRecords) return;
    this.addressRecords = records;
    this.invalidate();
  }

  setRooflines(enabled: boolean) {
    if (this.rooflinesEnabled === enabled) return;
    this.rooflinesEnabled = enabled;
    this.invalidate();
  }

  private invalidate(keepDisplayed = false) {
    this.version++;
    this.failed = false;
    if (this.computing && !keepDisplayed) {
      this.worker?.terminate();
      this.worker = null;
    }
    this.computing = false;
    // Keep the old origin, masks and buffers as a unit until the replacement
    // is ready. Clearing only on a new pin or distant jump avoids tile flashes.
    if (!keepDisplayed) this.output = null;
    this.scheduleRebuild();
  }

  onAdd(map: MapLibreMap, gl: WebGL2RenderingContext) {
    // Replacing a MapLibre style can skip onRemove. Keep the CPU buffers
    // across a style swap, but never the previous context's GPU resources.
    if (this.map) this.onRemove();
    this.map = map;
    this.renderer = new THREE.WebGLRenderer({ canvas: map.getCanvas(), context: gl, antialias: true });
    this.renderer.autoClear = false;
    this.camera.matrixAutoUpdate = false;
    this.lighting = new MapLighting(this.renderer, this.scene);
    this.lighting.update(this.display);
    this.scene.add(this.tiles, this.models.group);
  }

  setVisible(visible: boolean) {
    this.isVisible = visible;
    if (!visible) {
      this.cancelRebuild();
      this.clearTiles();
    } else this.scheduleRebuild();
    this.map?.triggerRepaint();
  }

  scheduleRebuild() {
    if (!this.map || !this.isVisible || this.pendingRebuild !== null) return;
    this.pendingRebuild = requestAnimationFrame(() => {
      this.pendingRebuild = null;
      this.rebuild();
    });
  }

  private cancelRebuild() {
    if (this.pendingRebuild === null) return;
    cancelAnimationFrame(this.pendingRebuild);
    this.pendingRebuild = null;
  }

  private prepare(input: MeshInput) {
    const version = this.version;
    this.sent = version;
    if (!input.data?.captures.length || typeof Worker === "undefined") {
      this.output = buildMapMeshes(input);
      return;
    }
    const failed = () => {
      this.worker?.terminate();
      this.worker = null;
      this.failed = true;
      this.computing = false;
      this.output = null;
      this.sent = this.version;
      this.scheduleRebuild();
    };
    try {
      if (!this.worker) {
        this.worker = new Worker(new URL("./map-estimates/mesh.worker.ts", import.meta.url));
        this.worker.onmessage = ({ data }: MessageEvent<{ version: number; result: MeshOutput }>) => {
          if (data.version !== this.version || !this.map) return;
          this.computing = false;
          this.output = data.result;
          this.scheduleRebuild();
        };
        this.worker.onerror = failed;
      }
      this.computing = true;
      this.worker.postMessage({ version, input });
    } catch {
      failed();
    }
  }

  rebuild() {
    this.cancelRebuild();
    const map = this.map;
    if (!map || !this.isVisible || !this.renderer || !map.getLayer(this.id)) return;
    const center = map.getCenter();
    const focus = { lon: center.lng, lat: center.lat };
    if (this.output && !this.data && Math.abs(this.output.origin.lon - focus.lon) + Math.abs(this.output.origin.lat - focus.lat) > .02) {
      this.output = null;
      this.version++;
    }
    if (this.sent !== this.version || !this.output) {
      const input: MeshInput = {
        origin: this.data?.origin ?? focus, data: this.data, selected: this.selected, coverage: this.sceneCoverage, terrain:this.terrain,
        records: this.addressRecords.filter(r => r.ring_meters?.length >= 3 &&
          (r.boundary_source === "crm" || (this.rooflinesEnabled && r.rooflines?.parts?.length))),
        experimental: this.rooflinesEnabled,
      };
      if (this.sent !== this.version) this.prepare(input);
      // The verified address is useful immediately, even offline or while
      // the independent neighbourhood is being triangulated in the worker.
      this.output ??= buildMapMeshes({ ...input, data: null, experimental: false });
    }
    if (this.installed !== this.output) this.install(this.output);
    this.rebuildTiles(map);
    map.triggerRepaint();
  }

  private install(output: MeshOutput) {
    this.installed = output;
    const { lon, lat } = output.origin;
    this.anchorMerc = MercatorCoordinate.fromLngLat([lon, lat]);
    // Scene metres use the Web Mercator ellipsoid, whereas MapLibre's
    // meterInMercatorCoordinateUnits uses a spherical mean radius.
    this.meterScale = 1 / (WORLD * Math.cos(lat * Math.PI / 180));
    this.masks = new Footprints();
    for (const shape of output.footprints) this.masks.add(shape);
    for (const record of this.addressRecords) {
      if (record.boundary_source !== "crm" || !record.suppressed_centroid || !record.suppressed_ring_meters?.length) continue;
      const { dx, dy, scale } = registration(record.suppressed_centroid, lon, lat);
      this.masks.add({ ring: record.suppressed_ring_meters.map(([x, y]) => [dx + x * scale, dy + y * scale]), holes: [] });
    }
    this.installedGround=this.terrain;
    this.lighting?.setGround(this.terrain ? localGround(this.terrain,output.origin) : null);
    this.models.install(output);
    this.lighting?.update(this.display);
    this.onModels?.({ data: this.computing ? null : this.data, counts: output.counts, failed: this.failed });
  }

  private rebuildTiles(map: MapLibreMap) {
    const features = map.querySourceFeatures("local-vector", { sourceLayer: "building" });
    const positions: number[] = [], colors: number[] = [];
    const ground=this.installedGround && this.installed && localGround(this.installedGround,this.installed.origin);
    function append(points: number[], hex: number, pad?:ReturnType<typeof foundation>) {
      const { r, g, b } = new THREE.Color(hex);
      for (let i = 0; i < points.length; i += 3) {
        const z=points[i+2];
        positions.push(points[i], points[i + 1], pad ? (z<=0 ? pad.min-.2 : z+pad.base) : z);
        colors.push(r, g, b);
      }
    }
    const project = (points: number[][]) => {
      const local = points.map(([lon, lat]): ScenePoint => {
        const p = MercatorCoordinate.fromLngLat([lon, lat]);
        return [(p.x - this.anchorMerc.x) / this.meterScale, (this.anchorMerc.y - p.y) / this.meterScale];
      });
      const first = local[0], last = local.at(-1);
      if (last && first[0] === last[0] && first[1] === last[1]) local.pop();
      return local;
    };
    const seen = new Set<string>();
    for (const { geometry, properties: props } of features) {
      if (seen.size >= MAX_BUILDINGS) break;
      const ridge = numeric(props.ridge_height) || numeric(props.render_height) || numeric(props.height, 6);
      if (ridge < 2) continue;
      const eave = Math.min(numeric(props.eave_height) || ridge * .6, ridge);
      const polygons = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.type === "MultiPolygon" ? geometry.coordinates : [];
      for (const [boundary, ...gaps] of polygons) {
        if (!boundary?.length) continue;
        const lon = boundary.reduce((n, p) => n + p[0], 0) / boundary.length;
        const lat = boundary.reduce((n, p) => n + p[1], 0) / boundary.length;
        if (withinCoverage(lon, lat, this.sceneCoverage)) continue;
        const key = lon.toFixed(7) + "," + lat.toFixed(7);
        if (seen.has(key)) continue;
        seen.add(key);
        const ring = project(boundary), holes = gaps.map(project).filter(h => h.length >= 3);
        if (ring.length < 3 || this.masks.match({ ring, holes }, .25)) continue;
        const pad=ground && foundation(ground,ring,eave);
        if (ground && !pad) continue;
        const { wall, roof } = buildRoofSections({
          ring, holes, eave, ridge, roofType: String(props.roof_type ?? (ridge - eave < .8 ? "flat" : "hipped")),
          ridgeAngleDeg: props.ridge_angle != null ? -numeric(props.ridge_angle) : null,
        });
        append(wall, 0xd5d8d5, pad);
        append(roof, roofColour(lon, lat), pad);
      }
    }
    this.clearTiles();
    if (!positions.length) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    geometry.computeVertexNormals();
    this.tiles.add(new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: .92, side: THREE.DoubleSide, flatShading: true,
    })));
  }

  private clearTiles() {
    for (const child of this.tiles.children) if (child instanceof THREE.Mesh) {
      child.geometry.dispose();
      child.material.dispose();
    }
    this.tiles.clear();
  }

  pick(x: number, y: number) {
    if (!this.map || !this.isVisible) return;
    const canvas = this.map.getCanvas();
    const hit = this.models.pick(this.camera.projectionMatrix, 2 * x / canvas.clientWidth - 1, 1 - 2 * y / canvas.clientHeight, canvas);
    if (!hit) return;
    const version = this.installed;
    // Ray hits are in scene metres. A roof hides the terrain, so the map's
    // ground intersection along the same screen ray can be metres away.
    const groundBelow = this.installedGround && version
      ? localGround(this.installedGround, version.origin)(hit.point.x, hit.point.y) : undefined;
    // The wall skirt extends into the hillside to close gaps. It is not a visible face.
    if (hit.kind === "building" && groundBelow != null && hit.point.z < groundBelow - .15) return;
    const screenPoint = (): [number, number] | undefined => {
      if (this.installed !== version || !this.isVisible) return;
      const p = hit.point.clone().applyMatrix4(this.camera.projectionMatrix);
      if (p.z < -1 || p.z > 1) return;
      return [(1 + p.x) * canvas.clientWidth / 2, (1 - p.y) * canvas.clientHeight / 2];
    };
    return { ...hit, groundBelow, screenPoint, historical: !!hit.vicmap && this.display.historicalHeights };
  }

  render(gl: WebGL2RenderingContext, options: CustomRenderMethodInput) {
    if (!this.renderer || !this.map || !this.isVisible) return;
    const local = new THREE.Matrix4().makeTranslation(this.anchorMerc.x, this.anchorMerc.y, 0)
      .scale(new THREE.Vector3(this.meterScale, -this.meterScale, this.meterScale));
    this.camera.projectionMatrix.fromArray(options.defaultProjectionData.mainMatrix).multiply(local);
    this.models.beforeRender(this.camera.projectionMatrix);
    this.renderer.resetState();
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    this.renderer.render(this.scene, this.camera);
  }

  onRemove() {
    this.cancelRebuild();
    this.map = null;
    this.worker?.terminate();
    this.worker = null;
    if (this.computing) this.invalidate();
    this.installed = null;
    this.models.clear();
    this.clearTiles();
    this.lighting?.dispose();
    this.lighting = undefined;
    this.scene.clear();
    this.renderer?.dispose();
    this.renderer = null;
  }
}
