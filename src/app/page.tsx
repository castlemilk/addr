import { redirect } from "next/navigation";
import { sampleSlope,suburbCoverage } from "@/lib/landing-data";
import { globalSuggestions } from "@/lib/suburbs/lookup";
import { communityAreas, communityMatches } from "@/lib/community/search";
import { coordinateQuery } from "@/lib/address-matches";
import Platform from "@/components/landing/Platform";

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
  // The records near a pin are shown with the rest of what addr does. The browser keeps the #nearby on the way.
  if (typeof query.example === "string") redirect("/everything?"+new URLSearchParams({ example:query.example }));
  // A shared lookup opens its candidates without choosing a property.
  const communityQuery = typeof query.community === "string" ? query.community.trim().slice(0,128) : "";
  const initialQuery = !communityQuery && typeof query.q === "string" ? query.q.trim().slice(0,128) : "";
  const communities = communityQuery ? communityAreas(communityQuery) ?? initialMatches(communityQuery) : undefined;
  return <Platform slope={sampleSlope()} coverage={suburbCoverage()}
    communityQuery={communityQuery} communities={communities && communityMatches(communities)}
    initialQuery={initialQuery} initialMatches={initialMatches(initialQuery)} />;
}
