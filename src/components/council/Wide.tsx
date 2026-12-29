"use client";

import { useEffect,useRef,useState,type ReactNode } from "react";
import ui from "./wide.module.css";

/** A table wider than its page. Its edge fades for as long as there are more columns that way. */
export default function Wide({label,children}:{label:string;children:ReactNode}) {
  const box=useRef<HTMLDivElement>(null),[more,setMore]=useState(false);
  const look=()=>{const b=box.current;if (b) setMore(b.scrollWidth-b.clientWidth-b.scrollLeft>4);};
  useEffect(()=>{
    const watch=new ResizeObserver(look);
    if (box.current) { watch.observe(box.current);if (box.current.firstElementChild) watch.observe(box.current.firstElementChild); }
    return ()=>watch.disconnect();
  },[]);
  return <div ref={box} className={ui.wide} data-more={more} tabIndex={0} role="region" aria-label={label} onScroll={look}>{children}</div>;
}
