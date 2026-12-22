"use client";

import Link from "next/link";
import { ArrowRight, BellRing } from "lucide-react";
import { collect, weeklyUrl } from "@/lib/brief/week";
import { count } from "@/lib/suburbs/format";
import { useSchedule, useWeek } from "./useWeek";

export default function WeeklyAlert() {
  const {due,today,settings}=useSchedule();
  const {weeks}=useWeek(due,today);
  if (!due) return null;
  const items=collect(weeks,settings);
  const total=items.length;
  if (!total) return null;
  const council=items.every(item=>item.scope.level==="council");
  return <aside className="addr-weekly-alert" aria-label="Weekly alert">
    <Link prefetch={false} href={weeklyUrl}>
      <BellRing size={17} aria-hidden/>
      <strong>{count(total,council ? "council update" : "update")} in your weekly digest</strong>
      <ArrowRight size={17} aria-hidden/>
    </Link>
  </aside>;
}
