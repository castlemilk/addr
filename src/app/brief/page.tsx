import LocalBrief from "@/components/brief/LocalBrief";
import "../suburbs/suburbs.css";

export const dynamic="force-dynamic";
export const metadata={title:"Local brief | addr",robots:{index:false,follow:false}};

export default function BriefPage() {
  return <LocalBrief/>;
}
