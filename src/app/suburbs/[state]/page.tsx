import { notFound,redirect } from "next/navigation";
import { states } from "@/lib/suburbs/types";

export default async function StatePage({params}:{params:Promise<{state:string}>}) {
  const state=(await params).state.toUpperCase();
  if (!states.some(s=>s===state)) notFound();
  redirect("/suburbs?state="+state);
}
