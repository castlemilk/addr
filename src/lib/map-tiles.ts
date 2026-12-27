/**
 * Where a map gets its pictures. The mock environment (scripts/mock) has no way out to the live map services, so it
 * draws one picture for every tile. The address keeps the place, so each tile is still asked for on its own.
 */
export function mapTiles(live:string,kind:"aerial"|"street"="aerial") {
  if (process.env.NEXT_PUBLIC_ADDR_MOCK!=="1") return live;
  return (typeof window==="undefined" ? "" : window.location.origin)+"/mock/"+kind+".png?"+live.replace(/^https?:\/\//,"").replaceAll("?","&");
}
