import type { Metadata } from "next";
import Directory from "@/components/suburbs/Directory";
import { Shell } from "@/components/suburbs/Common";
import PageNote from "@/components/shell/PageNote";
import { snapshot } from "@/lib/suburbs/database";
import "./suburbs.css";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Explore Australian suburbs | addr",description:"Explore ABS localities, official house medians, population, amenities, planning and available properties."};

export default function SuburbsPage() {
  let release;
  try { release=snapshot().release; } catch { /* Keep the rest of addr available without the optional register. */ }
  return release ? <Directory release={release}/> :
    <Shell><main className="su-width"><PageNote art="map-and-compass" title="Suburb profiles aren’t here yet" links={[["Find an address","/#search"],["Open the map","/map"],["Community","/community"]]}>
      <p>This copy of addr doesn’t have the national suburb register installed, so there are no suburbs to list. The rest of addr works without it.</p></PageNote></main></Shell>;
}
