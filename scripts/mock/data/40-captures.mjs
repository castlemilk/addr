// Aerial photos of the made-up streets with what a scan would have found in them, a dated pair for Compare photos, and
// the per-address results of the scan. The registers, the map and the property pages all read these.
import { plan } from "../lib/property.mjs";

export const about="street photos and address results";
export async function build({data,python}) {
  plan(data);
  await python("scripts.mock.data.property",["captures"]);
}
