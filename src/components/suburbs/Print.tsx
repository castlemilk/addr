"use client";

import { useState } from "react";
import Image from "next/image";
import { hasOriginalLandscape,landscapeSrc } from "@/lib/community/landscapes";
import type { Suburb } from "@/lib/suburbs/types";
import ui from "./masthead.module.css";

/** A suburb's own print when it has one, and the first letter on sky blue when it doesn't. */
export default function Print({s}:{s:Pick<Suburb,"salCode"|"name">}) {
  const [failed,setFailed]=useState(false);
  const own=hasOriginalLandscape(s.salCode) && !failed;
  return <span className={ui.print} aria-hidden>{own ?
    <Image alt="" src={landscapeSrc(s.salCode)} fill sizes="260px" style={{objectPosition:"70% center"}} onError={()=>setFailed(true)}/> : s.name[0]}</span>;
}
