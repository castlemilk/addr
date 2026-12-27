// Rain and creek gauges, wind stations, summer heat and mapped water. Every reading is invented.
import { plan } from "../lib/property.mjs";

export const about="rain, wind, heat and mapped water";
export async function build({data,python}) {
  plan(data);
  await python("scripts.mock.data.property",["weather"]);
}
