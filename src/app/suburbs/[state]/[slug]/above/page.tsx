import "../../../suburbs.css";
import { notFound } from "next/navigation";
import Above,{type Depth} from "@/components/above/Above";
import { squareAt } from "@/lib/scan/squares";
import { snapshot } from "@/lib/suburbs/database";
import { searchSuburbs } from "@/lib/suburbs/search";
import { measures,type Measure } from "@/lib/suburbs/types";

export const dynamic="force-dynamic";
export const metadata={title:"Mooroolbark from above | addr",description:"Roofs and trees across Mooroolbark, one square of aerial photo at a time."};

// The pin of 27 Cambridge Road, the sample home on the landing page.
const SAMPLE_PIN={lat:-37.790327284591605,lon:145.3125874810044};
const reach:Measure[]=["population","income","rent","elevation","bushfire","planning","flood","price","properties"];

/** How far each measure reaches. Without the national snapshot the page leaves this part out. */
function depth():{rows:Depth[];localities?:number} {
  try {
    const {release}=snapshot();
    const rows=reach.map(measure=>({label:measures[measure],
      value:measure==="properties" ? release.coverage.installed ?? 0 : searchSuburbs({measure,limit:1}).measured}));
    return {rows:rows.filter(r=>r.value>0).sort((a,b)=>b.value-a.value),localities:release.geographicLocalities};
  } catch {
    return {rows:[]};
  }
}

// The scan covers one suburb. Others get this page when they have squares of their own.
export default async function AbovePage({params}:{params:Promise<{state:string;slug:string}>}) {
  const {state,slug}=await params;
  if (state.toLowerCase()!=="vic" || slug!=="mooroolbark") notFound();
  const {rows,localities}=depth();
  return <Above home={Math.max(0,squareAt(SAMPLE_PIN.lat,SAMPLE_PIN.lon))} depth={rows} localities={localities}/>;
}
