import "../suburbs/suburbs.css";
import Homes from "@/components/homes/Homes";

// The address says how the list is ordered and narrowed.
export const dynamic="force-dynamic";
export const metadata={title:"Homes for sale | addr",description:"Homes for sale, ordered by the sun they get at the hour you choose.",robots:{index:false,follow:false}};
export default function HomesPage() { return <Homes/>; }
