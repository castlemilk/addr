import { redirect } from "next/navigation";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { getAddressById } from "@/lib/geo-engine";
import { propertyMapping } from "@/lib/property-register";
import Platform from "@/components/landing/Platform";
import { neighbourhoodSample } from "@/lib/neighbourhood-sample";

const mapParameters = ["address", "addressUuid", "lat", "lon", "zoom", "pitch", "studio", "crm", "selectScene"];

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
  const initialQuery = typeof query.q === "string" ? query.q.trim().slice(0,128) : "";
  return <Platform street={neighbourhoodSample()} slope={sampleSlope()} initialQuery={initialQuery} />;
}
