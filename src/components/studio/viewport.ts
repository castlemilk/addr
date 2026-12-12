import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import type { Deep3DBuildingData, Deep3DModelOutput } from "@/lib/deep-3d-model";
import { MapModels } from "@/lib/map-estimates/display";
import type { MeshOutput } from "@/lib/map-estimates/mesh";
import { DEFAULT_DISPLAY, type LayerDisplay } from "@/lib/map-estimates/types";
import { roofColorFor } from "@/lib/roof-geometry";
import type { buildingSurface } from "@/lib/roof-surface";
import { DEFAULT_RELIEF, DEFAULT_SUN, GRID_SIZE, studioUV, sunDirection, type StudioFrame } from "@/lib/studio-site";

export type RenderMode = "textured" | "heatmap" | "wireframe" | "clay" | "hybrid";
export type Surface = {
  aerial: HTMLCanvasElement | null; relief: Deep3DModelOutput | null; sections: ReturnType<typeof buildingSurface> | null;
};
export type Appearance = {
  mode: RenderMode; building: boolean; parcel: boolean; crowns: boolean; edges: boolean; orbit: boolean;
  projectPhoto: boolean; plan: boolean; trace: boolean; compare: boolean; contours: boolean;
};

function clearGroup(group: THREE.Group) {
  for (const child of [...group.children]) {
    if (child instanceof THREE.Mesh || child instanceof THREE.Line) child.geometry.dispose();
    group.remove(child);
  }
}

function surfacePath(ring: [number, number][], frame: StudioFrame, relief: Deep3DModelOutput | null, scale: number, closed = true) {
  const vertices: THREE.Vector3[] = [];
  const last = GRID_SIZE - 1;
  const index = (offset: number) => THREE.MathUtils.clamp((.5 + offset / frame.width) * last,0,last);
  function at(east:number,north:number) {
    if (!relief) return 0;
    const x=index(east), y=index(-north);
    const i=Math.min(last-1,Math.floor(x)), j=Math.min(last-1,Math.floor(y));
    const k=j*GRID_SIZE+i, z=relief.heightfield;
    // Match the two triangles of PlaneGeometry, including the shared diagonal.
    const u=x-i, v=y-j;
    return u+v<=1 ? z[k]*(1-u-v)+z[k+1]*u+z[k+GRID_SIZE]*v
      : z[k+GRID_SIZE+1]*(u+v-1)+z[k+1]*(1-v)+z[k+GRID_SIZE]*(1-u);
  }
  ring.forEach(([x, y], i) => {
    if (!closed && i===ring.length-1) {
      vertices.push(new THREE.Vector3(x*frame.scale,at(x,y)*scale+.025,-y*frame.scale));
      return;
    }
    const [ex, ey] = ring[(i + 1) % ring.length];
    const dx = ex - x, dy = ey - y;
    const steps = relief ? Math.max(1, Math.min(2 * GRID_SIZE, Math.ceil(Math.hypot(dx, dy) * last / frame.width))) : 1;
    for (let j = 0; j < steps; j++) {
      const east = x + dx * j / steps, north = y + dy * j / steps;
      vertices.push(new THREE.Vector3(east * frame.scale, at(east,north) * scale + .025, -north * frame.scale));
    }
  });
  return vertices;
}

/** One renderer per open site. Camera interaction never depends on imagery or depth requests. */
export function createViewport(canvas: HTMLCanvasElement, frame: StudioFrame, ridge: number) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x142334);
  const camera = new THREE.PerspectiveCamera(40, 1, .03, 300);
  // A perspective top view moves the eaves away from their ground coordinates.
  // Use a separate orthographic camera for pixel-to-outline comparisons.
  const plan = new THREE.OrthographicCamera(-16, 16, 16, -16, .01, 300);
  plan.position.set(0, 120, 0);
  plan.up.set(0, 0, -1);
  plan.lookAt(0, 0, 0);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = .12;
  controls.autoRotateSpeed = 1.35;
  controls.maxPolarAngle = Math.PI / 2 - .065;
  controls.minDistance = Math.max(.35, frame.span * frame.scale * .15);
  controls.maxDistance = 110;
  const pan = new OrbitControls(plan, canvas);
  pan.enabled = false;
  pan.enableRotate = false;
  pan.mouseButtons.LEFT = THREE.MOUSE.PAN;
  pan.touches.ONE = THREE.TOUCH.PAN;
  pan.minZoom = .5;
  pan.maxZoom = 8;
  const sun = new THREE.DirectionalLight(0xfff9ef, 2);
  function light({ azimuth, elevation, shadows }: typeof DEFAULT_SUN) {
    sun.position.set(...sunDirection(azimuth, elevation)).multiplyScalar(32);
    sun.castShadow = shadows;
    invalidate();
  }
  sun.shadow.mapSize.set(1024, 1024);
  const radius = Math.max(10, frame.span * frame.scale, ridge * frame.scale * 2);
  Object.assign(sun.shadow.camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: .5, far: 65 });
  sun.shadow.normalBias = .015;
  sun.shadow.bias = -.0003;
  scene.add(new THREE.HemisphereLight(0xf5faff, 0x959da4, 1.8), sun);

  const base = new THREE.Mesh(new THREE.BoxGeometry(32.05, .35, 32.05), new THREE.MeshStandardMaterial({ color: 0x324357 }));
  base.position.y = -.18;
  const geometry = new THREE.PlaneGeometry(32, 32, GRID_SIZE - 1, GRID_SIZE - 1);
  geometry.rotateX(-Math.PI / 2);
  const surfaceMaterial = new THREE.MeshStandardMaterial({ color: 0x344659, roughness: 1, side: THREE.DoubleSide });
  const plane = new THREE.Mesh(geometry, surfaceMaterial);
  plane.receiveShadow = true;
  const photoMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const photograph = new THREE.Mesh(new THREE.PlaneGeometry(32, 32).rotateX(-Math.PI / 2), photoMaterial);
  photograph.visible = false;
  const wire = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    wireframe: true, color: 0x80d6d2, transparent: true, opacity: .36,
  }));
  wire.position.y = .01;
  const grid = new THREE.GridHelper(32, 32, 0x90bec9, 0x506779);
  grid.position.y = .008;
  const house = new THREE.Group(), outlines = new THREE.Group(), parcel = new THREE.Group(), crowns = new THREE.Group();
  const contours = new THREE.Group();
  const estimates = new MapModels(invalidate);
  // The shared map meshes are east, north, up. Studio looks down the Y axis.
  estimates.group.rotation.x = -Math.PI / 2;
  estimates.group.visible = false;
  scene.add(estimates.group);
  let installed: MeshOutput | null = null;
  let siteDisplay = DEFAULT_DISPLAY;
  const trace = new THREE.Group(), comparison = new THREE.Group();
  // Native WebGL lines are only one device pixel wide on most displays. Keep
  // the trace readable over both light tiles and dark vegetation at any zoom.
  const ink = { transparent: true, depthTest: false, depthWrite: false };
  const underlay = new LineMaterial({ ...ink, color: 0x051220, linewidth: 4, opacity: .64 });
  const eaveLine = new LineMaterial({ ...ink, color: 0xff84b8, linewidth: 2.4 });
  const foldLine = new LineMaterial({ ...ink, color: 0x67ffeb, linewidth: 1.7 });
  const dash = frame.scale * frame.span / 46;
  const dashed = { ...ink, dashed: true, dashSize: dash, gapSize: dash * .72 };
  const otherLine = new LineMaterial({ ...dashed, color: 0xffd36d, linewidth: 2.3 });
  const otherBase = new LineMaterial({ ...dashed, color: 0x051220, linewidth: 4, opacity: .66 });
  function traceEdges(segments: number[], material: LineMaterial) {
    const alternate = material === otherLine;
    for (const stroke of [alternate ? otherBase : underlay, material]) {
      const lines = new LineSegments2(new LineSegmentsGeometry().setPositions(segments), stroke);
      if (alternate) lines.computeLineDistances();
      lines.renderOrder = alternate ? (stroke === otherBase ? 4 : 5)
        : stroke === underlay ? 1 : stroke === foldLine ? 2 : 3;
      (alternate ? comparison : trace).add(lines);
    }
  }
  function traceRing(ring: [number, number][], material: LineMaterial) {
    const vertices = ring.map(([x,y]) => [x * frame.scale, .1, -y * frame.scale]);
    traceEdges(vertices.flatMap((p,i) => [...p, ...vertices[(i+1) % vertices.length]]), material);
  }
  for (const ring of frame.comparison) traceRing(ring, otherLine);
  comparison.visible = false;
  scene.add(base, plane, wire, grid, house, outlines, parcel, crowns, contours, photograph, trace, comparison);
  const walls = new THREE.MeshStandardMaterial({ color: 0xede7de, side: THREE.DoubleSide, flatShading: true });
  const roof = new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, flatShading: true });
  const line = new THREE.LineBasicMaterial({ color: 0x162a3a, transparent: true, opacity: .56 });
  // Some mapped parcels extend past the edges of the centred aerial.
  renderer.localClippingEnabled = true;
  const clippingPlanes = [
    new THREE.Plane(new THREE.Vector3(1, 0, 0), 16), new THREE.Plane(new THREE.Vector3(-1, 0, 0), 16),
    new THREE.Plane(new THREE.Vector3(0, 0, 1), 16), new THREE.Plane(new THREE.Vector3(0, 0, -1), 16),
  ];
  const boundary = new THREE.LineBasicMaterial({ color: 0x53fff0, clippingPlanes });
  const contourLine = new THREE.LineBasicMaterial({color:0xffde87,clippingPlanes,transparent:true,opacity:.88});
  const canopyLine = new THREE.LineBasicMaterial({ color: 0xbaff86, clippingPlanes });
  const canopyFill = new THREE.MeshBasicMaterial({
    color: 0x35d25d, transparent: true, opacity: .32, depthWrite: false, side: THREE.DoubleSide, clippingPlanes,
  });
  let roofColour = 0x465465;
  let ground = 0, heightScale = frame.scale * DEFAULT_RELIEF * 1.5;
  let aerial: THREE.CanvasTexture | null = null, heatmap: THREE.CanvasTexture | null = null;
  let appearance: Appearance = { mode: "textured", building: true, parcel: true, crowns: false, edges: true, orbit: false,
    projectPhoto: true, plan: false, trace: true, compare: false, contours: false };
  let animation = 0, disposed = false;
  let lastModel: Deep3DBuildingData | null | undefined;
  let lastSurface: Deep3DModelOutput | null = null;

  // Render only during camera movement, damping, auto-orbit or an explicit model change.
  function invalidate() {
    if (!animation && !disposed) animation = requestAnimationFrame(render);
  }
  function render() {
    animation = 0;
    if (disposed) return;
    const changed = appearance.plan ? pan.update() : controls.update();
    renderer.render(scene, appearance.plan ? plan : camera);
    if (changed || controls.autoRotate) invalidate();
  }
  controls.addEventListener("change", invalidate);
  pan.addEventListener("change", invalidate);
  light(DEFAULT_SUN);
  // In plan view leave room for the camera strip as well as off-centre lot corners.
  const extent = new THREE.Vector2();
  for (const ring of frame.parcel) {
    for (const [x, y] of ring) {
      extent.x = Math.max(extent.x, Math.min(16, Math.abs(x) * frame.scale));
      extent.y = Math.max(extent.y, Math.min(16, Math.abs(y) * frame.scale));
    }
  }
  const container = canvas.parentElement!;
  let topView = false, fittedDistance = 0;
  let interacted = false;
  const manual = () => { interacted = true; };
  controls.addEventListener("start", manual);
  const verticalSpace = () => THREE.MathUtils.clamp(1 - 172 / container.clientHeight, .42, .82);
  function fitDistance(direction: THREE.Vector3) {
    const span = frame.span * frame.scale || 22;
    const height = ridge * heightScale;
    const tangent = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const lotFit = topView ? Math.max(extent.x * 1.12 / camera.aspect, extent.y * 1.38) / tangent : 0;
    let distance = Math.max(1.6, span * 1.85, height * 3.1, lotFit);
    const horizontal = new THREE.Vector3().crossVectors(camera.up, direction).normalize();
    const vertical = new THREE.Vector3().crossVectors(direction, horizontal);
    const corner = new THREE.Vector3();
    const space = verticalSpace();
    function include(x: number, y: number, z: number) {
      corner.set(x, y - height * .38, z);
      const width = Math.abs(corner.dot(horizontal)) / (.86 * camera.aspect);
      const verticalFit = Math.abs(corner.dot(vertical)) / space;
      distance = Math.max(distance, corner.dot(direction) + Math.max(width, verticalFit) / tangent);
    }
    for (const [u,v] of frame.footprint?.ring ?? []) {
      for (const y of [0,height]) include((u - .5) * 32, y, (v - .5) * 32);
    }
    if (appearance.crowns) {
      for (const [outer] of frame.crowns) for (const [x,y] of outer) {
        if (Math.max(Math.abs(x),Math.abs(y)) <= frame.width/2) include(x * frame.scale,0,-y * frame.scale);
      }
    }
    if (estimates.group.visible) for (const mesh of estimates.group.children) {
      if (!mesh.visible || !(mesh instanceof THREE.Mesh) || mesh.name === "tree/depth") continue;
      const p = mesh.geometry.getAttribute("position");
      for (let i=0; i<p.count; i++) {
        include(p.getX(i) * frame.scale, p.getZ(i) * heightScale, -p.getY(i) * frame.scale);
      }
    }
    return distance;
  }
  function reset(overhead = false, slope?: number) {
    topView = overhead;
    const height = ridge * heightScale;
    controls.target.set(0, ground * heightScale + height * .38, 0);
    // Opposite the cross-slope direction, downhill reads from left to right.
    const azimuth = THREE.MathUtils.degToRad(slope ?? 0);
    const angle = (slope!=null ? new THREE.Vector3(Math.cos(azimuth),.16,Math.sin(azimuth))
      : overhead ? new THREE.Vector3(0, 1, .0001) : new THREE.Vector3(.62, .82, 1)).normalize();
    fittedDistance = fitDistance(angle);
    camera.position.copy(controls.target).addScaledVector(angle, fittedDistance);
    controls.update();
    invalidate();
  }

  // Fit the union once so hiding the alternate drawing never moves the photo.
  // Two traces linked to a unit can fall on entirely different parts of a site.
  const planBounds = new THREE.Box2();
  for (const [u,v] of frame.footprint?.ring ?? []) {
    planBounds.expandByPoint(new THREE.Vector2((u - .5) * 32, (.5 - v) * 32));
  }
  for (const [x,y] of frame.comparison[0] ?? []) {
    planBounds.expandByPoint(new THREE.Vector2(x * frame.scale, y * frame.scale));
  }
  const centre = planBounds.getCenter(new THREE.Vector2());
  const size = planBounds.getSize(new THREE.Vector2());
  function framePlan() {
    const half = Math.max(1, size.x / (1.6 * camera.aspect), size.y / (2 * verticalSpace()));
    plan.left = centre.x - half * camera.aspect;
    plan.right = centre.x + half * camera.aspect;
    plan.top = centre.y + half;
    plan.bottom = centre.y - half;
    plan.updateProjectionMatrix();
  }
  const resize = () => {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    framePlan();
    renderer.setSize(w, h, false);
    if (!fittedDistance) {
      reset();
    } else {
      // Preserve the user's zoom and bearing when a mobile sheet changes height.
      const direction = camera.position.clone().sub(controls.target);
      const zoom = direction.length() / fittedDistance;
      fittedDistance = fitDistance(direction.normalize());
      camera.position.copy(controls.target).addScaledVector(direction, fittedDistance * zoom);
      controls.update();
    }
    invalidate();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();

  function showEstimates() {
    estimates.group.visible = !appearance.plan && (!lastSurface || lastSurface.datum!=null);
    const textured = appearance.mode === "textured" || appearance.mode === "hybrid";
    estimates.setDisplay(siteDisplay, textured ? aerial : null);
  }

  function display(next: Appearance) {
    appearance = next;
    const { mode, plan: comparing } = next;
    controls.enabled = !comparing;
    pan.enabled = comparing;
    photograph.visible = comparing;
    photoMaterial.map = aerial;
    photoMaterial.color.set(aerial ? 0xffffff : 0x314659);
    photoMaterial.needsUpdate = true;
    trace.visible = comparing && next.trace;
    comparison.visible = trace.visible && next.compare;
    plane.visible = !comparing;
    const texture = mode === "heatmap" ? heatmap : mode === "textured" || mode === "hybrid" ? aerial : null;
    surfaceMaterial.map = texture;
    surfaceMaterial.color.set(texture ? 0xffffff : mode === "clay" ? 0xb4c2c7 : 0x2d4154);
    surfaceMaterial.needsUpdate = true;
    grid.visible = !comparing && !texture && !lastSurface && mode === "textured";
    wire.visible = !comparing && (mode === "hybrid" || mode === "wireframe");
    wire.material.opacity = mode === "hybrid" ? .22 : .45;
    roof.map = next.projectPhoto && (mode === "textured" || mode === "hybrid") ? aerial : null;
    roof.needsUpdate = true;
    roof.color.set(roof.map ? 0xffffff : mode === "clay" ? 0xd1d9d9 : mode === "wireframe" ? 0x8cf3ed : roofColour);
    walls.wireframe = roof.wireframe = mode === "wireframe";
    house.visible = !comparing && next.building;
    outlines.visible = !comparing && next.building && next.edges && mode !== "wireframe";
    parcel.visible = !comparing && next.parcel;
    contours.visible = !comparing && next.contours && lastSurface?.datum!=null;
    contourLine.color.set(mode==="clay" || mode==="heatmap" ? 0x15464d : 0xffde87);
    crowns.visible = !comparing && next.crowns;
    showEstimates();
    canopyLine.color.set(mode === "clay" ? 0x006439 : 0xbaff86);
    boundary.color.set(mode === "clay" ? 0x08648b : 0x53fff0);
    controls.autoRotate = !comparing && next.orbit;
    invalidate();
  }

  function setTexture(current: THREE.CanvasTexture | null, next: HTMLCanvasElement | null) {
    if (current?.image === next) return current;
    current?.dispose();
    if (!next) return null;
    const texture = new THREE.CanvasTexture(next);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    return texture;
  }

  function drawOutlines(relief: Deep3DModelOutput | null) {
    clearGroup(parcel);
    clearGroup(crowns);
    clearGroup(contours);
    if (relief?.datum!=null) for (const line of frame.contours) {
      const points = surfacePath(line, frame, relief, heightScale, false);
      contours.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), contourLine));
    }
    const trace = (ring: [number, number][], material: THREE.LineBasicMaterial) => {
      const vertices = surfacePath(ring, frame, relief, heightScale);
      return new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(vertices), material);
    };
    for (const ring of frame.parcel) parcel.add(trace(ring, boundary));
    for (const polygon of frame.crowns) {
      for (const ring of polygon) crowns.add(trace(ring, canopyLine));
      // A flat fill would cut across relief, so only drape the line on raised terrain.
      if (relief) continue;
      const [outer, ...holes] = polygon.map(ring => ring.map(([x, y]) => new THREE.Vector2(x, y)));
      const shape = new THREE.Shape(outer);
      shape.holes = holes.map(hole => new THREE.Path(hole));
      const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape), canopyFill);
      fill.rotation.x = -Math.PI / 2;
      fill.scale.setScalar(frame.scale);
      fill.position.y = .015;
      crowns.add(fill);
    }
  }

  function update(bld: Deep3DBuildingData | null, surface: Surface, gain: number) {
    aerial = setTexture(aerial, surface.aerial);
    heatmap = setTexture(heatmap, surface.relief?.heatmap ?? null);
    const scale = frame.scale * gain * 1.5;
    if (lastModel === bld && lastSurface === surface.relief && scale === heightScale) {
      display(appearance);
      return;
    }
    const redrawLines = lastModel === undefined || lastSurface !== surface.relief || scale !== heightScale;
    lastModel = bld;
    lastSurface = surface.relief;
    const previousGround = ground * heightScale;
    heightScale = scale;
    estimates.group.scale.set(frame.scale, frame.scale, heightScale);
    estimates.group.position.y = .03;
    const metrics = surface.relief?.metrics;
    ground = metrics?.groundHeightMeters ?? 0;
    const pos = geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) pos.setY(i, (surface.relief?.heightfield[i] ?? 0) * heightScale);
    pos.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    clearGroup(house); clearGroup(outlines); clearGroup(trace);
    if (redrawLines) drawOutlines(surface.relief);
    if (bld && surface.sections) {
      const { sections } = surface;
      roofColour = roofColorFor(bld.roofMaterial, bld.roofType === "gabled" ? 0x9c5239 : 0x465465);
      for (const ring of [bld.ringMeters, ...bld.holesMeters ?? []]) traceRing(ring, eaveLine);
      function add(positions: number[], material: THREE.MeshStandardMaterial) {
        if (!positions.length) return;
        const out = new Float32Array(positions.length);
        for (let i = 0; i < positions.length; i += 3) {
          out[i] = positions[i] * frame.scale;
          out[i + 1] = (positions[i + 2] + ground) * heightScale + .03;
          out[i + 2] = -positions[i + 1] * frame.scale;
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(out, 3));
        if (material === roof) geometry.setAttribute("uv", new THREE.BufferAttribute(studioUV(positions, frame.width), 2));
        geometry.computeVertexNormals();
        const mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = mesh.receiveShadow = true;
        house.add(mesh);
        const creases = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 5), line);
        if (material === roof) traceEdges(Array.from(creases.geometry.getAttribute("position").array), foldLine);
        creases.renderOrder = 2;
        outlines.add(creases);
      }
      add(sections.wall, walls);
      add(sections.roof, roof);
      // scripts/studio-check.mjs uses the triangle counts as its empty-mesh guard.
      console.info(`[Deep3D] roof mesh: ${sections.wall.length / 9} wall tris, ${sections.roof.length / 9} roof tris, scale ${frame.scale.toFixed(3)} u/m`);
    }
    const offset = ground * heightScale - previousGround;
    controls.target.y += offset;
    camera.position.y += offset;
    display(appearance);
  }

  function move(rotation: number, zoom = 1) {
    manual();
    if (appearance.plan) {
      plan.zoom = THREE.MathUtils.clamp(plan.zoom / zoom, pan.minZoom, pan.maxZoom);
      plan.updateProjectionMatrix();
      invalidate();
      return;
    }
    const offset = camera.position.clone().sub(controls.target);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), rotation).multiplyScalar(zoom);
    camera.position.copy(controls.target).add(offset);
    controls.update();
    invalidate();
  }
  return {
    update, display, move, light,
    reset(overhead: boolean, slope?:number) { manual(); reset(overhead,slope); },
    siteLayers(output: MeshOutput | null, settings: LayerDisplay) {
      const first = !installed && output;
      if (installed !== output) {
        if (output) estimates.install(output);
        else estimates.clear();
        installed = output;
      }
      siteDisplay = settings;
      showEstimates();
      // A crown link can open before the map finishes loading. Frame it
      // once, keeping the user's zoom for every later layer or source switch.
      if (first && appearance.crowns && !interacted && !appearance.plan) reset(topView);
    },
    resetPlan() { pan.reset(); invalidate(); },
    snapshot() {
      renderer.render(scene, appearance.plan ? plan : camera);
      const link = document.createElement("a");
      link.download = `addr-model-${Date.now()}.png`;
      link.href = canvas.toDataURL("image/png");
      link.click();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(animation);
      controls.removeEventListener("change", invalidate);
      controls.removeEventListener("start", manual);
      controls.dispose();
      pan.removeEventListener("change", invalidate);
      pan.dispose();
      observer.disconnect();
      estimates.clear();
      clearGroup(house); clearGroup(outlines); clearGroup(parcel); clearGroup(crowns); clearGroup(trace); clearGroup(comparison);
      clearGroup(contours); contourLine.dispose();
      aerial?.dispose(); heatmap?.dispose();
      geometry.dispose(); grid.dispose(); base.geometry.dispose(); photograph.geometry.dispose();
      eaveLine.dispose(); foldLine.dispose(); underlay.dispose(); photoMaterial.dispose();
      otherLine.dispose(); otherBase.dispose();
      for (const material of [base.material, wire.material, surfaceMaterial, walls, roof, line, boundary, canopyLine, canopyFill]) material.dispose();
      sun.shadow.dispose();
      renderer.dispose();
    },
  };
}
