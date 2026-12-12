import type { DatabaseSync } from "node:sqlite";

/** Surface numbers are register-local. Use only the fingerprint of the exact
 * GeoJSON for joins with independently released planning and elevation data. */
export function surfaceValues(index:DatabaseSync,region:string,lookup:(key:string)=>number|undefined) {
  const values=new Map<number,number>();
  const sites=index.prepare("SELECT surface,key FROM site WHERE surface IN "+
    "(SELECT surface FROM address WHERE (?='ALL' OR suburb=?) AND surface IS NOT NULL)");
  for (const site of sites.iterate(region,region)) {
    const value=lookup(String(site.key));
    if (value!==undefined && Number.isFinite(value)) values.set(Number(site.surface),value);
  }
  return values;
}
