"use client";

import { RefreshCw } from "lucide-react";

export function Loading({text="Loading evidence…"}:{text?:string}) {
  return <div className="su-loading" role="status"><span/>{text}</div>;
}
export function Failure({message,retry}:{message:string;retry?:()=>void}) {
  return <div className="su-note su-fail" role="alert"><p>{message}</p>
    <button className="su-button" onClick={()=>retry && !message.includes("release changed") ? retry() : window.location.reload()}>
      <RefreshCw size={14}/>{message.includes("release changed")?"Reload":"Try again"}</button></div>;
}
