import "../suburbs/suburbs.css";
import LocalBrief from "@/components/brief/LocalBrief";

export const dynamic="force-dynamic";
export const metadata={title:"Local brief | addr",robots:{index:false,follow:false}};

export default function BriefPage() {
  return <LocalBrief/>;
}
