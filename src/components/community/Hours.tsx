"use client";

import { useState } from "react";
import { PenLine } from "lucide-react";
import { current,threadUrl,voices,type HourNote } from "@/lib/community/model";
import { count } from "@/lib/suburbs/format";
import { clock,lightAt,sunOn } from "@/lib/sun";
import { useQuery } from "../suburbs/Common";
import HourSky from "../views/HourSky";
import Track from "../views/Track";
import Avatar from "./Avatar";
import { ThreadLink } from "./Messages";
import { useSession } from "./client";

// The skies only set a mood, so one middle-of-Australia autumn day stands in for every place.
const middle={lat:-34,lon:146.5};
const first=5,hours=Array.from({length:24},(_,i)=>(i+first)%24);
const said=({author}:HourNote)=>author.persona ? voices[author.persona].name+", a persona by @"+author.name : "@"+author.name;

/** What a place is like through the day, in its own people's words. An hour with nothing said stays empty. */
export default function Hours({notes}:{notes:HourNote[]}) {
  const {page:{location:{trail}},startPost}=useSession();
  const {params,change}=useQuery();
  const place=current(trail),chosen=params.get("hour");
  const byHour=new Map(notes.map(n=>[n.hour,n]));
  const [at,choose]=useState(()=>hours.indexOf(chosen!=null && Number(chosen)<24 ? Number(chosen) : notes[0]?.hour ?? 17));
  const hour=hours[at],note=byHour.get(hour);
  return <section className="co-hours" aria-labelledby="hours-title">
    <h2 id="hours-title">{place.label} through the day</h2>
    <Track label="Hour of the day" at={at} choose={choose} every={3} stops={hours.map(h=>{const n=byHour.get(h),{altitude}=sunOn(middle,10,91,h);
      return {label:clock(h),name:clock(h),say:n ? n.title : "Nothing said yet",
        picture:<span className="co-hour-stop">{n ? <Avatar member={n.author} size={44}/> : <HourSky light={lightAt(altitude,h<12)} altitude={altitude}/>}</span>};})}>
      {note ? <span className="co-note"><strong><ThreadLink url={threadUrl(note.id)}>{note.title}</ThreadLink></strong>
        <span>{said(note)}, about {clock(hour)}.{note.notes>1 && " "+count(note.notes,"note")+" for this hour."}</span></span> :
        <span className="co-note"><strong>What’s it like at {clock(hour)}?</strong><span>Nobody has said yet. Traffic, light, noise or a good time for a walk all help.</span></span>}
    </Track>
    <div className="co-hours-do">
      <button type="button" className="su-button su-small" onClick={()=>startPost({title:"",body:"",topic:"Discussion",hour})}><PenLine size={15}/>Say what {clock(hour)} is like</button>
      {note && (chosen==null || Number(chosen)!==hour) && <button type="button" className="su-text" onClick={()=>change({hour:String(hour),offset:null})}>Only posts about {clock(hour)}</button>}
      {chosen!=null && <button type="button" className="su-text" onClick={()=>change({hour:null,offset:null})}>Posts about any hour</button>}
    </div>
  </section>;
}
