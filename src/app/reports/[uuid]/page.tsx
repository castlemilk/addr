import { notFound } from "next/navigation";
import Report from "@/components/suburbs/Report";
import "../../explore/explore.css";
import "../../suburbs/suburbs.css";

export const dynamic="force-dynamic";
export const metadata={title:"Property report | addr",robots:{index:false,follow:false}};

export default async function ReportPage({params}:{params:Promise<{uuid:string}>}) {
  const {uuid}=await params;
  if (!/^(?:vicmap-addr-[1-9]\d{0,14}|[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})$/.test(uuid)) notFound();
  return <Report uuid={uuid}/>;
}
