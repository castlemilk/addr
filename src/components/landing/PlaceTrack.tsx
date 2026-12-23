import { useRef,type KeyboardEvent,type PointerEvent } from "react";
import Image from "next/image";
import { landscapeSrc } from "@/lib/community/landscapes";
import { places } from "@/lib/landing-places";
import styles from "./front.module.css";

const last=places.length-1;

/** Small prints under the big one. Press one, slide across them, or use the arrow keys. */
export default function PlaceTrack({at,choose}:{at:number;choose:(at:number)=>void}) {
  const root=useRef<HTMLDivElement>(null);
  const under=(event:PointerEvent<HTMLDivElement>)=>{
    const {left,width}=event.currentTarget.getBoundingClientRect();
    if (width>0) choose(Math.max(0,Math.min(last,Math.floor((event.clientX-left)/width*places.length))));
  };
  function key(event:KeyboardEvent) {
    const next={ArrowRight:at+1,ArrowDown:at+1,ArrowLeft:at-1,ArrowUp:at-1,Home:0,End:last}[event.key];
    if (next==null) return;
    event.preventDefault();
    const to=(next+places.length)%places.length;
    choose(to);
    root.current?.querySelectorAll("button")[to]?.focus();
  }
  return <div ref={root} className={styles.track} role="radiogroup" aria-label="Change the place" onKeyDown={key}
    onPointerMove={event=>{if (event.pointerType==="mouse" && event.buttons===1) under(event);}}>
    {places.map((place,i)=><button key={place.sal} type="button" role="radio" aria-checked={i===at} tabIndex={i===at ? 0 : -1}
      onPointerDown={event=>{if (event.pointerType==="mouse" && !event.button) choose(i);}} onClick={()=>choose(i)}>
      <span><Image alt="" src={landscapeSrc(place.sal)} fill sizes="200px" draggable={false}/></span>{place.name}</button>)}
  </div>;
}
