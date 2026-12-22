import * as THREE from "three";
import type { MeshBatch, ModelHit } from "./mesh";

function tip({ survey, ground }: ModelHit) {
  if (survey) return new THREE.Vector3(...survey.xy, (ground ?? 0) + survey.height);
}

// A readable annotation remains centred on the actual top of each ruler.
// Draw the points in one pass. No screen-size adjustment enters the mesh,
// ground, sunlight calculations or exported geographic coordinates.
export function surveyMarks(batch: MeshBatch) {
  const tips: THREE.Vector3[] = [];
  for (const {info} of batch.hits) {
    const point = tip(info);
    if (point) tips.push(point);
  }
  const geometry = new THREE.BufferGeometry().setFromPoints(tips);
  const size = { value: 10 };
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, depthTest: false,
    uniforms: { size },
    vertexShader: `
      uniform float size;
      void main() {
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
        gl_PointSize = size;
      }`,
    fragmentShader: `
      void main() {
        float r = length(gl_PointCoord - 0.5) * 2.;
        vec3 amber = vec3(1., .71, .13);
        vec3 ink = vec3(.22, .14, .045);
        vec3 colour = mix(amber, ink, smoothstep(.45, .58, r));
        colour = mix(colour, vec3(1.), smoothstep(.68, .8, r));
        gl_FragColor = vec4(colour, 1. - smoothstep(.82, 1., r));
      }`,
  });
  const points = new THREE.Points(geometry, material);
  points.name = "tree_survey/tips";
  points.renderOrder = 10;
  points.onBeforeRender = renderer => {
    const canvas = renderer.domElement;
    size.value = 10 * canvas.width / Math.max(1, canvas.clientWidth);
  };
  return points;
}

/** Select the nearest visible tip in CSS pixels. The extra margin helps
 * tapping the same historical point when zoomed out or on a pitched map. */
export function pickSurvey(batch: MeshBatch, projection: THREE.Matrix4, x: number, y: number,
  viewport: { clientWidth: number; clientHeight: number }) {
  let best: (ModelHit & { point: THREE.Vector3 }) | undefined;
  let distance = 10;
  const clip = new THREE.Vector4();
  for (const {info} of batch.hits) {
    const point = tip(info);
    if (!point) continue;
    clip.set(point.x, point.y, point.z, 1).applyMatrix4(projection);
    if (clip.w <= 0 || Math.max(Math.abs(clip.x),Math.abs(clip.y),Math.abs(clip.z)) > clip.w) continue;
    const dx = (clip.x/clip.w - x) * viewport.clientWidth/2;
    const dy = (clip.y/clip.w - y) * viewport.clientHeight/2;
    const d = Math.hypot(dx, dy);
    if (d < distance) {
      best = { ...info, point };
      distance = d;
    }
  }
  return best;
}
