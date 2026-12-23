import Image from "next/image";
import { useState } from "react";
import { Globe2, House, MapPin, MapPinned, Milestone } from "lucide-react";
import { landscapeSrc } from "@/lib/community/landscapes";
import type { Level, PlaceChoice } from "@/lib/community/model";

const levels={country:Globe2,state:MapPinned,suburb:MapPin,street:Milestone,property:House};
export function LocationIcon({level,size=16}:{level:Level;size?:number}) {
  const Icon=levels[level];
  return <Icon size={size} aria-hidden/>;
}

// Neighbouring ABS codes sample different parts of a shared print. The
// three coprime periods together exceed the range of five-digit codes.
export function framing(scene:string,code:number) {
  // Keep the boats on the left of the harbour print in narrow views.
  const x=code*37%67;
  const focus=(scene==="harbour" ? x/6 : 23+x)+"% "+(15+code*53%71)+"%";
  return {objectPosition:focus,transformOrigin:focus,scale:1+(code%23)/100};
}

export default function PlaceThumbnail({place,sizes="110px"}:{place:PlaceChoice;sizes?:string}) {
  const scene=place.level==="country" || place.level==="state" ? place.key : place.landscape;
  const [failed,setFailed]=useState<string>();
  if (!scene || failed===scene) return <LocationIcon level={place.level}/>;
  const style=place.level==="suburb" && place.key!==scene ? framing(scene,Number(place.key)) : undefined;
  return <span className="co-place-thumb" data-scene={scene} aria-hidden>
    <Image alt="" src={landscapeSrc(scene)} fill style={style} sizes={sizes} onError={()=>setFailed(scene)}/>
  </span>;
}
