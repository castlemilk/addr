// What lies around each home: parcels and roads, survey marks, who supplies power and water, and the drains of one street.
import { plan } from "../lib/property.mjs";

export const about="surroundings, survey marks, service areas and drains";
export async function build({data,python}) {
  plan(data);
  await python("scripts.mock.data.property",["around"]);
}
