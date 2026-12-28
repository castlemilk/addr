export type At={lat:number;lon:number};
/** The house number stands on the same point, and higher up on the home that is chosen. The price sits above it. */
export const above=(at:At,chosen?:At|null):[number,number]=>[0,chosen && Math.abs(at.lat-chosen.lat)<1e-5 && Math.abs(at.lon-chosen.lon)<1e-5 ? -34 : -16];
