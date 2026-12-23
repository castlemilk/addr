import Homes from "@/components/homes/Homes";
import "../suburbs/suburbs.css";

export const metadata={title:"Homes for sale | addr",description:"Homes for sale, ordered by the sun they get at the hour you choose.",robots:{index:false,follow:false}};
export default function HomesPage() { return <Homes/>; }
