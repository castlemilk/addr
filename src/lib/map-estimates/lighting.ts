import * as THREE from "three";
import type { Ground } from "../elevation";
import { sunDirection } from "../studio-site";
import { DETAIL_RADIUS, type LayerDisplay } from "./types";

/** One sun in the neighbourhood's east, north, up frame. Keep the shadow map
 * stationary while the map camera moves. The ground receives only shade,
 * leaving the underlying basemap, address evidence and street names intact. */
export class MapLighting {
  readonly sun = new THREE.DirectionalLight(0xfff8e8, 1.85);
  private level=0;
  private ground = new THREE.Mesh(
    new THREE.PlaneGeometry(DETAIL_RADIUS * 2.5, DETAIL_RADIUS * 2.5, 80, 80),
    new THREE.ShadowMaterial({ color: 0x183543, opacity: .24, side: THREE.DoubleSide, depthWrite: false }),
  );

  constructor(private renderer: THREE.WebGLRenderer, scene: THREE.Scene) {
    const { shadow } = this.sun;
    const span = DETAIL_RADIUS + 30;
    shadow.mapSize.set(2048, 2048);
    Object.assign(shadow.camera, { left: -span, right: span, bottom: -span, top: span, near: 1, far: 700 });
    shadow.camera.updateProjectionMatrix();
    shadow.normalBias = .035;
    shadow.bias = -.0001;
    this.ground.position.z = .012;
    this.ground.receiveShadow = true;
    this.ground.renderOrder = -1;
    this.ground.material.forceSinglePass = true;
    const fill = new THREE.DirectionalLight(0xbad9ff, .42);
    fill.position.set(-160, -120, 90);
    scene.add(new THREE.AmbientLight(0xffffff, 1.28), this.sun, this.sun.target, fill, this.ground);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.shadowMap.autoUpdate = false;
  }

  setGround(sample:Ground | null) {
    this.level=sample?.(0,0) ?? 0;
    this.sun.target.position.z=this.level;
    const geometry=this.ground.geometry;
    const points=geometry.getAttribute("position");
    for (let i=0;i<points.count;i++) {
      const z=sample?.(points.getX(i),points.getY(i));
      points.setZ(i,z ?? (sample ? this.level-100 : 0));
    }
    points.needsUpdate=true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  }

  update({ sun: { azimuth, elevation, shadows }, kinds }: LayerDisplay) {
    const [east, up, south] = sunDirection(azimuth, elevation);
    this.sun.position.set(east, -south, up).multiplyScalar(350);
    this.sun.position.z+=this.level;
    this.ground.visible = this.sun.castShadow = shadows && kinds.length > 0;
    this.renderer.shadowMap.needsUpdate = this.sun.castShadow;
  }

  dispose() {
    this.sun.shadow.dispose();
    this.ground.geometry.dispose();
    this.ground.material.dispose();
  }
}
