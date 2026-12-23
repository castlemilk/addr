import { Suspense } from "react";
import Measured from "@/components/measured/Measured";
import "../suburbs/suburbs.css";

export const metadata={title:"How addr measures a home | addr",description:"One Mooroolbark roof, from an aerial photo to its size, pitch and rain, with the guesses marked."};
export default function MeasuredPage() { return <Suspense><Measured/></Suspense>; }
