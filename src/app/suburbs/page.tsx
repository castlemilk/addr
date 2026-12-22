import type { Metadata } from "next";
import Directory from "@/components/suburbs/Directory";
import { Failure,Shell } from "@/components/suburbs/Common";
import { snapshot } from "@/lib/suburbs/database";
import "./suburbs.css";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Explore Australian suburbs | addr",description:"Explore ABS localities, official house medians, population, amenities, planning and available properties."};

export default function SuburbsPage() {
  let release;
  try { release=snapshot().release; } catch { /* Keep the rest of addr available without the optional register. */ }
  return release ? <Directory release={release}/> :
    <Shell><main className="su-width"><h1>Explore suburbs</h1><Failure message="The national suburb snapshot is unavailable."/></main></Shell>;
}
