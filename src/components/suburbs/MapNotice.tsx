"use client";

import { RefreshCw } from "lucide-react";

/** A sun coming up over a line, while something loads. It keeps still for people who ask for less movement. */
export function Sunrise() {
  return <svg className="addr-sunrise" viewBox="0 0 60 34" width="60" height="34" aria-hidden focusable="false">
    <circle cx="30" cy="16" r="8"/><path d="M0 30H60V44H0Z"/><path d="M4 30H56"/></svg>;
}

export function Loading({text="Loading evidence…"}:{text?:string}) {
  return <div className="su-loading" role="status"><Sunrise/>{text}</div>;
}
export function Failure({message,retry}:{message:string;retry?:()=>void}) {
  return <div className="su-note su-fail" role="alert"><p>{message}</p>
    <button className="su-button" onClick={()=>retry && !message.includes("release changed") ? retry() : window.location.reload()}>
      <RefreshCw size={14}/>{message.includes("release changed")?"Reload":"Try again"}</button></div>;
}
