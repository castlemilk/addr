// Ground heights, planning controls, the site index and title records, through addr's own Python builders. The flood
// study addr keeps private is left out, and nothing here stands in for it: the overlays are plain invented shapes.
import { plan } from "../lib/property.mjs";

export const about="ground heights, planning controls and sites";
export async function build({data,python}) {
  plan(data);
  await python("scripts.mock.data.property",["ground"]);
}
