import { redirect } from "next/navigation";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { getAddressById } from "@/lib/geo-engine";
import { snapshot } from "@/lib/suburbs/database";
import { globalSuggestions } from "@/lib/suburbs/lookup";
import { communityAreas, communityMatches } from "@/lib/community/search";
import { coordinateQuery } from "@/lib/address-matches";
import { propertyMapping } from "@/lib/property-register";
import Platform from "@/components/landing/Platform";
import { nearbyExamples } from "@/lib/nearby-examples";
import { neighbourhoodSample } from "@/lib/neighbourhood-sample";

export const metadata = {
  description: "Research Australian homes and suburbs. Explore property maps and 3D models, follow council updates and join local discussions.",
};

const mapParameters = ["address", "addressUuid", "lat", "lon", "zoom", "pitch", "studio", "crm", "selectScene"];

function initialMatches(query:string) {
  // Serve the same locality and address matches as the live combobox.
  // coordinates and fallback providers still use the interactive lookup.
  if (!query || coordinateQuery(query)) return;
  try {
    const matches=globalSuggestions(query);
    if (matches.length) return matches;
  } catch {
    // The client can still try the place and address services.
  }
}

function sampleSlope() {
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

function suburbCoverage() {
  try {
    const { release,manifest }=snapshot();
    return { localities:release.geographicLocalities,installed:release.coverage.installed??0,addresses:release.addresses,priced:manifest.marketLocalities??0 };
  } catch {
    // The counts are optional. Without the snapshot, the section leaves them out.
  }
}

export default async function Home({ searchParams }: PageProps<"/">) {
  // Keep existing CRM, scene, studio and saved address links working at their original URLs.
  const query = await searchParams;
  if (mapParameters.some(key => key in query)) {
    const params = new URLSearchParams();
    for (const [key, values] of Object.entries(query)) {
      if (values !== undefined) for (const value of [values].flat()) params.append(key, value);
    }
    redirect(`/map?${params}`);
  }
  // A shared lookup opens its candidates without choosing a property.
  const communityQuery = typeof query.community === "string" ? query.community.trim().slice(0,128) : "";
  const initialQuery = !communityQuery && typeof query.q === "string" ? query.q.trim().slice(0,128) : "";
  const communities = communityQuery ? communityAreas(communityQuery) ?? initialMatches(communityQuery) : undefined;
  return <Platform nearby={await nearbyExamples()} street={neighbourhoodSample()} slope={sampleSlope()} coverage={suburbCoverage()}
    communityQuery={communityQuery} communities={communities && communityMatches(communities)}
    initialQuery={initialQuery} initialMatches={initialMatches(initialQuery)} />;
}
