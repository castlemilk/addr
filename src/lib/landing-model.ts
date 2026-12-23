import example from "@/components/landing/cambridge.json";

/** A plane fitted to the lot. Without one the ground is level. */
export type Ground={ grade:number; bearing:number };
const { points, faces, walls } = example;
const radians = (value: number) => value * Math.PI / 180;
const grid = Array.from({ length: 31 }, (_, index) => (index - 15) * 3);
export const surfaces = [...walls, ...faces];

// One coordinate system for the plan, oblique drawing and cast shadows.
// The compact snapshot contains local metres only. Keep the heavy renderer and
// full address catalogue out of the public page.
// The sun is an azimuth clockwise from north and a height above the horizon, in degrees.
export function drawModel(angle: number, altitude: number, light: { azimuth:number; height:number }, slope?:Ground) {
  const turn = radians(angle), elevation = radians(altitude);
  const sin = Math.sin(turn), cos = Math.cos(turn);
  const azimuth = radians(light.azimuth);
  const sun = radians(light.height);
  const sx = Math.sin(azimuth), sy = Math.cos(azimuth);
  // Intersect the sun ray with the fitted lot plane, in local east/north metres.
  const bearing = radians(slope?.bearing ?? 0);
  const fall = (slope?.grade ?? 0) / 100;
  const ground = (x:number,y:number) => -fall*(x*Math.sin(bearing)+y*Math.cos(bearing));
  const cast = 1 / (Math.tan(sun)-ground(sx,sy));
  const vertices=points.map(([x,y,z])=>[x,y,z===0 ? ground(x,y) : z]);
  const extent = Math.max(...vertices.map(([x,y,z]) =>
    Math.abs(((x + 1.5) * sin + y * cos) * Math.sin(elevation) + z * Math.cos(elevation))));
  const scale = Math.min(14, 185 / extent);
  function project([x, y, z]: number[]) {
    return [380 + scale * ((x + 1.5) * cos - y * sin),
      222 - scale * (((x + 1.5) * sin + y * cos) * Math.sin(elevation) + z * Math.cos(elevation))];
  }
  const projected = vertices.map(project);
  const shadow = vertices.map(([x,y,z]) => {
    const distance=cast*(z-ground(x,y));
    const u=x-sx*distance,v=y-sy*distance;
    return project([u,v,ground(u,v)]);
  });
  const xy = (p: number[]) => p.map(value => value.toFixed(2)).join(",");
  const polygon = (indices: number[], source = projected) => indices.map(i => xy(source[i])).join(" ");
  const onGround = ([x,y]:number[])=>xy(project([x,y,ground(x,y)]));
  const line = (a: number[], b: number[]) => "M" + onGround(a) + "L" + onGround(b);
  function lit(face: number[]) {
    const [a,b,c] = face.map(i => points[i]);
    const u = b.map((n,i) => n-a[i]), v = c.map((n,i) => n-a[i]);
    const x = u[1]*v[2] - u[2]*v[1], y = u[2]*v[0] - u[0]*v[2], z = u[0]*v[1] - u[1]*v[0];
    const dot = ((x*sx + y*sy) * Math.cos(sun) + z * Math.sin(sun)) * Math.sign(z);
    return Math.max(0, dot / (Math.hypot(x, y, z) || 1));
  }
  return {
    polygon, shadow, projected, lit, line,
    gridPath: grid.map(n => line([n,-45,0],[n,45,0]) + line([-45,n,0],[45,n,0])).join(""),
    backToFront: walls.toSorted((a,b) => (projected[a[0]][1] + projected[a[1]][1]) - (projected[b[0]][1] + projected[b[1]][1])),
  };
}
