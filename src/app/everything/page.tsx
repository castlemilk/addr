import "../suburbs/suburbs.css";
import Everything from "@/components/everything/Everything";
import { mooroolbark,sampleSlope,suburbCoverage } from "@/lib/landing-data";
import { nearbyExamples } from "@/lib/nearby-examples";
import { neighbourhoodSample } from "@/lib/neighbourhood-sample";

export const metadata={title:"Everything addr does | addr",description:"Every feature in addr, with a link to each one on a real place, and ten to try on the page."};
// The samples come from the records on this computer, which can change while the app runs.
export const dynamic="force-dynamic";

export default async function EverythingPage() {
  return <Everything coverage={suburbCoverage()} shown={{street:neighbourhoodSample(),nearby:await nearbyExamples(),slope:sampleSlope(),homes:mooroolbark()}}/>;
}
