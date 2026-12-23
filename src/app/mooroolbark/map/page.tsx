import Link from "next/link";
import type { Metadata } from "next";
import { daylightFonts } from "@/lib/daylight-fonts";
import { WorkbenchNav } from "@/components/shell/WorkbenchNav";
import { districtMap } from "@/lib/mooroolbark";
import { CoverageMap } from "./CoverageMap";
import "../suburb.css";

export const dynamic = "force-dynamic";
export const metadata: Metadata = {
  title: "Mooroolbark roof coverage map | addr",
};
export default async function MapView({searchParams}: {searchParams:Promise<{pfi?:string}>}) {
  const { pfi } = await searchParams;
  const selected = pfi && /^[1-9]\d{0,10}$/.test(pfi) ? Number(pfi) : undefined;
  const data = districtMap();
  return (
    <main className={`mb-work daylight-tool ${daylightFonts}`}>
      <header className="mb-nav">
        <WorkbenchNav />
      </header>
      <div className="mb-content">
        <header className="mb-heading">
          <div>
            <p>Property coverage</p>
            <h1>Mooroolbark map</h1>
          </div>
          <Link className="mb-local" href="/mooroolbark">
            Search addresses
          </Link>
        </header>
        {data ? (
          <CoverageMap key={selected} data={data} selected={selected} />
        ) : (
          <p>The Mooroolbark register is unavailable.</p>
        )}
      </div>
    </main>
  );
}
