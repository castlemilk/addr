import "../suburbs/suburbs.css";
import { Suspense } from "react";
import Measured from "@/components/measured/Measured";
import { Loading,Shell } from "@/components/suburbs/Common";

export const metadata={title:"How addr measures a home | addr",description:"One Mooroolbark roof, from an aerial photo to its size, pitch and rain, with the guesses marked."};
export default function MeasuredPage() { return <Suspense fallback={<Shell active="Property"><main className="su-width"><Loading text="Opening the measured roof…"/></main></Shell>}><Measured/></Suspense>; }
