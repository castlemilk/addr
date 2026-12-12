import type { Metadata } from "next";
import { Suspense } from "react";
import Explorer from "@/components/explorer/Explorer";
import "./explore.css";

export const metadata: Metadata = {
  title: "Property explorer | addr",
  description: "Inspect lot boundaries, buildings, tree cover and street frontages. Compare sites across the local address register.",
};

export default function ExplorePage() {
  return <Suspense fallback={<main className="explorer"><div className="ex-bounds ex-message" role="status">Opening the property explorer…</div></main>}>
    <Explorer />
  </Suspense>;
}
