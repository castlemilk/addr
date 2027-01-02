import type { Coverage } from "@/components/landing/Suburbs";
import { SAMPLE_ADDRESS } from "./explorer/street";
import { getAddressById } from "./geo-engine";
import { propertyMapping } from "./property-register";
import { SCANNED } from "./scan/ladder";
import { snapshot } from "./suburbs/database";
import { profile } from "./suburbs/search";

// What the front page and /everything show about real places, read from the records installed here.

export function sampleSlope() {
  try {
    const address=getAddressById(SAMPLE_ADDRESS.uuid);
    const elevation=address && propertyMapping(address)?.elevation;
    if (elevation?.bearing!=null) {
      const { grade,bearing,profiles }=elevation;
      return { grade,bearing,street:profiles.find(p=>p.street) };
    }
  } catch {
    // The public demonstration can also be built without local property indexes.
  }
}

export function suburbCoverage():Coverage|undefined {
  try {
    const { release,manifest }=snapshot();
    return { localities:release.geographicLocalities,installed:release.coverage.installed??0,addresses:release.addresses,priced:manifest.marketLocalities??0 };
  } catch {
    // The counts are optional. Without the snapshot, the section leaves them out.
  }
}

/** How homes are held in the one suburb with a full scan, for the band that reads it. */
export function mooroolbark() {
  try {
    const { census:c }=profile({ sal:SCANNED });
    return { houses:c.pct_separate_house??null,mortgage:c.pct_owned_mortgage??null,outright:c.pct_owned_outright??null,rented:c.pct_rented??null };
  } catch {
    // The band keeps its picture and leaves the Census lines out.
  }
}
