type Origin = { lon:number; lat:number };
type XY = [number,number];

const circumference = 40075016.686;
const northing = (lat:number) => Math.asinh(Math.tan(lat*Math.PI/180));

/** The same east/north metres as the registered photos and ground grid.
 * Keep the origin scale fixed for the whole view, including the inverse
 * used for GIS exports. A degree approximation can move boundary pixels. */
export function localMercator({lon,lat}:Origin) {
  const metres=circumference*Math.cos(lat*Math.PI/180);
  const north=northing(lat);
  return {
    project(x:number,y:number):XY {
      return [(x-lon)*metres/360,(northing(y)-north)*metres/(2*Math.PI)];
    },
    unproject(east:number,up:number):XY {
      return [lon+east*360/metres,Math.atan(Math.sinh(north+2*Math.PI*up/metres))*180/Math.PI];
    },
  };
}
