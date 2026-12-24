import type { Metadata } from "next";
import { Suspense } from "react";
import Explorer from "@/components/explorer/Explorer";
import { Loading } from "@/components/suburbs/MapNotice";
import SiteHeader from "@/components/shell/SiteHeader";
import { daylightFonts } from "@/lib/daylight-fonts";
import "./explore.css";

export const metadata: Metadata = {
  title: "Property explorer | addr",
  description: "Explore properties in 3D, compare slope and canopy, and try flood, shade and wind scenarios.",
};

export default function ExplorePage() {
  return <Suspense fallback={<div className={daylightFonts+" explorer"}>
    <SiteHeader active="Property"/><main className="ex-bounds ex-message"><Loading text="Opening the property explorer…"/></main></div>}>
    <Explorer />
  </Suspense>;
}
