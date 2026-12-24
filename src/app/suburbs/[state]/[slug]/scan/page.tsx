import "../../../suburbs.css";
import { notFound } from "next/navigation";
import Scan from "@/components/above/Scan";
import { districtTotals } from "@/lib/mooroolbark";
import { recorded,zoneName,type Coverage } from "@/lib/scan/record";

export const dynamic="force-dynamic";
export const metadata={title:"From photos to roofs | addr",description:"How far addr’s scan of Mooroolbark has got, and how sure it is of each roof."};

/** The installed register, or the last count written down in the repo. */
function coverage():{coverage:Coverage;live:boolean} {
  try {
    const found=districtTotals();
    if (found?.totals.numbered) {
      const {numbered,scanned,evidence,agreement}=found.totals;
      return {live:true,coverage:{numbered,scanned,evidence,agreement,
        zones:found.zones.map(z=>({name:zoneName(z.context),total:z.total,evidence:z.evidence,agreement:z.agreement}))}};
    }
  } catch {
    // An older register without these columns still has the written record.
  }
  return {live:false,coverage:recorded};
}

export default async function ScanPage({params}:{params:Promise<{state:string;slug:string}>}) {
  const {state,slug}=await params;
  if (state.toLowerCase()!=="vic" || slug!=="mooroolbark") notFound();
  return <Scan {...coverage()}/>;
}
