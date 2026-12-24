import type { Metadata } from "next";
import Home from "@/components/public/Home";
import { front } from "@/lib/public/front";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"addr | Get to know any suburb in Australia",
  description:"Look up any suburb in Australia. See its people, homes, prices and land, and what governments are changing there."};

export default async function HomePage({searchParams}:{searchParams:Promise<Record<string,string|string[]|undefined>>}) {
  const {q}=await searchParams;
  return <Home front={front()} initialQuery={typeof q==="string" ? q.trim().slice(0,128) : undefined}/>;
}
