// Local metric of the GRS80 ellipsoid. Used for address-scale distances of a few hundred metres.
// Keep full precision through the radius check. Do not use this approximation
// for long routes, elevation changes or coordinates across the date line.
const rad = Math.PI / 180;
const flattening = 1 / 298.257222101;
const e2 = flattening * (2 - flattening);
const semiMajor = 6378137;

function scale(latitude: number) {
  const phi = latitude * rad;
  const q = 1 - e2 * Math.sin(phi) ** 2;
  const n = semiMajor / Math.sqrt(q);
  return { metresLon: n * Math.cos(phi) * rad, metresLat: n * (1 - e2) / q * rad };
}

export function horizontalMetres([x1, y1]: number[], [x2, y2]: number[]) {
  const { metresLon, metresLat } = scale((y1 + y2) / 2);
  return Math.hypot((x2 - x1) * metresLon, (y2 - y1) * metresLat);
}

// East and north at the pin, with the prime meridian rotated to its longitude.
// Project both endpoints before interpolating a long edge. A constant scale
// in degrees can miss the nearest point on a road casement by centimetres.
// https://proj.org/en/stable/operations/conversions/topocentric.html
export function localTangent({lon,lat}:{lon:number;lat:number}) {
  const s=Math.sin(lat*rad),c=Math.cos(lat*rad);
  const radius=(sin:number)=>semiMajor/Math.sqrt(1-e2*sin*sin);
  const r=radius(s),x0=r*c,z0=r*(1-e2)*s;
  const project=([x,y]:number[]):[number,number]=>{
    const longitude=(x-lon)*rad,sin=Math.sin(y*rad);
    const n=radius(sin),horizontal=n*Math.cos(y*rad);
    return [horizontal*Math.sin(longitude),
      c*(n*(1-e2)*sin-z0)-s*(horizontal*Math.cos(longitude)-x0)];
  };
  // Only invert the nearby contact (within 120 m). Drop the tiny tangent
  // height above the ellipsoid. This frame supplies no elevation measurement.
  const unproject=([east,north]:[number,number])=>{
    const x=x0-s*north,z=z0+c*north;
    return {lon:lon+Math.atan2(east,x)/rad,lat:Math.atan2(z,Math.hypot(x,east)*(1-e2))/rad};
  };
  return {project,unproject};
}

// A rectangular candidate window must be *at least* the requested radius
// everywhere in the district. The east and north scales have different minima.
export function searchScale([, south, , north]: number[]) {
  const far = Math.max(Math.abs(south), Math.abs(north));
  const near = south <= 0 && north >= 0 ? 0 : Math.min(Math.abs(south), Math.abs(north));
  return { metresLon: scale(far).metresLon, metresLat: scale(near).metresLat };
}
