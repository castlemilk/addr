import { notFound } from "next/navigation";
import Home from "@/components/homes/Home";
import "../../suburbs/suburbs.css";

export const metadata={title:"Home for sale | addr",robots:{index:false,follow:false}};
export default async function HomePage({params}:{params:Promise<{id:string}>}) {
  const {id}=await params;
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(id) || id.length>64) notFound();
  return <Home key={id} id={id}/>;
}
