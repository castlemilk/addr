"use client";

import { Fragment, useState } from "react";
import Link from "next/link";
import { ArrowUpRight, Bell, BookOpen, Check, ChevronRight, Globe2, MessagesSquare, MessageCircleQuestion, Newspaper, Plus, Search } from "lucide-react";
import type { Match } from "@/lib/address-matches";
import { communityAreas, communityMatches } from "@/lib/community/search";
import { number } from "@/lib/suburbs/format";
import { current, placeUrl, topicsUrl, updatesUrl, type Children, type Level, type PlaceChoice } from "@/lib/community/model";
import Reel from "../shell/Reel";
import { Failure, Loading, Pages, SearchBox } from "../suburbs/Common";
import { ErrorLine, Modal, useAction, useRead, useSession } from "./client";
import { VoiceGuide } from "./Voices";
import PlaceThumbnail, { LocationIcon } from "./PlaceThumbnail";

const nextLevel:Record<Level,string>={country:"states and territories",state:"suburbs",suburb:"streets",street:"properties",property:""};
const levelNames:Record<Level,string>={country:"Everyone",state:"State or territory",suburb:"Suburb",street:"Street",property:"Home"};

export function FeedTabs({following=false}:{following?:boolean}) {
  const {page:{mode,location:{trail}}}=useSession();
  const key=current(trail).key;
  return <nav className="co-feed-tabs" aria-label="Community feed">
    <Link prefetch={false} aria-current={mode==="listing"?"page":undefined}
      href={following?"/community?view=following":placeUrl(key)}><MessagesSquare size={16}/>Discussions</Link>
    <Link prefetch={false} aria-current={mode==="updates"?"page":undefined}
      href={updatesUrl(key,following)}><Newspaper size={16}/>Updates</Link>
    {!following && <Link prefetch={false} aria-current={mode==="topics"?"page":undefined}
      href={topicsUrl(key)}><MessageCircleQuestion size={16}/>Topics</Link>}
  </nav>;
}

/** The three pages only their owner can see, side by side. */
export function YourTabs({view}:{view:string}) {
  const {page:{unread}}=useSession();
  return <nav className="co-yours" aria-label="Your places and threads">
    {[["following","Your places"],["mine","My threads"],["replies","Replies"]].map(([key,text])=>
      <Link key={key} prefetch={false} href={"/community?view="+key} aria-current={view===key ? "page" : undefined}>{text}
        {key==="replies" && unread>0 && <strong>{unread>99 ? "99+" : unread} new</strong>}</Link>)}
  </nav>;
}

function feedUrl(mode:string,key:string) {
  return mode==="topics"?topicsUrl(key):mode==="updates"?updatesUrl(key):placeUrl(key);
}

export function Trail({ancestors=false}:{ancestors?:boolean}) {
  const {page:{mode,location:{trail}}}=useSession();
  return <nav className="co-trail" aria-label="Location path">
    {ancestors && trail.length===1 && <><Globe2 size={16}/>National community</>}
    {(ancestors ? trail.slice(0,-1) : trail).map((p,i)=><Fragment key={p.key}>
      {i>0 && <ChevronRight size={14} aria-hidden/>}
      <Link prefetch={false} href={feedUrl(mode,p.key)}>{i===0 && <Globe2 size={15}/>}{p.label}</Link>
    </Fragment>)}
  </nav>;
}

function PlaceLink({place,detail,close}:{place:PlaceChoice;detail?:string;close?:()=>void}) {
  const {page:{mode}}=useSession();
  return <Link href={feedUrl(mode,place.key)} prefetch={false} onClick={close}>
    <PlaceThumbnail place={place}/>
    <span>{place.label}{detail && <small>{detail}</small>}</span><ChevronRight size={15}/>
  </Link>;
}

// States and suburbs have prints of their own. Streets and homes don't, so they stay in the list.
const pictured=(level:Level)=>level==="country" || level==="state";

export function Nearby() {
  const {page:{mode,children,location:{trail}}}=useSession();
  const {level,label}=current(trail);
  const places=children.results;
  if (!pictured(level) || places.length<2) return null;
  return <section className="co-nearby" aria-label={"Communities in "+label}>
    <Reel label={"Communities in "+label} noun="communities here" width={214} strip={places.map(p=><PlaceThumbnail key={p.key} place={p}/>)}>
      {places.map(p=><Link key={p.key} href={feedUrl(mode,p.key)} prefetch={false}><PlaceThumbnail place={p} sizes="230px"/>{p.label}</Link>)}
    </Reel>
  </section>;
}

export function LocationDialog({within,close}:{within:boolean;close:()=>void}) {
  const {page:{location:{trail}}}=useSession();
  const place=within ? current(trail) : {key:"AU",label:"Australia",level:"country" as const};
  const [term,setTerm]=useState("");
  const [offset,go]=useState(0);
  const global=!within && !!term;
  const national=global && communityAreas(term);
  const finder=useRead<{results:Match[]}>(global && !national ? "/api/explore/search?"+new URLSearchParams({q:term}) : "");
  const children=useRead<Children>(global ? "" : "/api/community?"+new URLSearchParams({children:place.key,q:term,offset:String(offset)}));
  const results=global ? communityMatches(national || finder.data?.results || []).map(item=>({target:item.place,detail:item.subtitle}))
    : children.data?.results.map(target=>({target,detail:""}));
  const request=global ? finder : children;
  const n=children.data?.total??0;
  const title=within ? "Browse "+nextLevel[place.level] : "Find a community";
  return <Modal title={title} close={close}>
    {within && <p className="co-fine">{place.label}</p>}
    <SearchBox label="Search locations" placeholder={within ? "Search "+nextLevel[place.level] : "Suburb, postcode, street or address"}
      value={term} onChange={q=>{setTerm(q);go(0);}}/>
    <div className="co-places co-find-results" key={term+":"+offset}>
      {request.pending && <Loading text="Finding locations…"/>}
      {request.error && <Failure message={request.error} retry={request.reload}/>}
      {!term && !within && <PlaceLink place={place} close={close}/>}
      {results?.map(({target,detail})=><PlaceLink place={target} key={target.key} detail={detail} close={close}/>)}
      {!request.pending && !request.error && results && results.length===0 && <p>No matching locations. Try another name or number.</p>}
    </div>
    {children.data && <Pages go={go} page={{offset,limit:20,total:n,nextOffset:offset+20<n ? offset+20 : undefined}}/>}
  </Modal>;
}

export function Follow() {
  const {page:{location:{trail},following},announce}=useSession();
  const {run,error,pending}=useAction();
  const {key,label}=current(trail);
  const active=following.some(p=>p.key===key);
  return <div><button className="su-button" aria-pressed={active} disabled={pending} onClick={()=>
    run({action:"follow",place:key,value:!active},()=>announce(active ? "Unfollowed "+label : "Following "+label))}>
    {active ? <Check size={16}/> : <Plus size={16}/>}{active ? "Following" : "Follow"}
  </button><ErrorLine text={error}/></div>;
}

/** Everything someone follows. A place that has left the register has no page, so this is where to stop following it. */
export function Followed({url,updates=false}:{url:(key:string)=>string;updates?:boolean}) {
  const {page:{following},announce}=useSession();
  const {run,error,pending}=useAction();
  if (!following.length) return null;
  return <><div className="co-interest">
    {following.map(p=>p.gone ? <span key={p.key}>{p.label}, no longer in the register <button type="button" className="su-text" disabled={pending}
      aria-label={"Unfollow "+p.label} onClick={()=>run({action:"follow",place:p.key,value:false},()=>announce("Unfollowed "+p.label))}>Unfollow</button></span> :
      <Link prefetch={false} href={url(p.key)} key={p.key}>{!updates && <Bell size={14}/>}{p.label}{updates && <ChevronRight size={14}/>}</Link>)}
  </div><ErrorLine text={error}/></>;
}

export function Sidebar({browse}:{browse:(within:boolean)=>void}) {
  const {page:{location,children,following,mode}}=useSession();
  const place=current(location.trail);
  const kind=nextLevel[place.level];
  const places=children.results;
  return <aside className="co-side">
    <section className="co-directory">
      <h2>Where this sits</h2>
      <ol className="co-levels">{location.trail.map(p=><li key={p.key}>
        <Link prefetch={false} href={feedUrl(mode,p.key)} aria-current={p.key===place.key ? "location" : undefined}>
          <LocationIcon level={p.level} size={18}/><span>{p.label}<small>{levelNames[p.level]}</small></span></Link></li>)}</ol>
      <Link className="co-evidence" prefetch={false} href={location.evidence}>{location.description}<ArrowUpRight size={15}/></Link>
      {places.length>0 && <>
        {(!pictured(place.level) || mode==="thread") && <><h3>{kind[0].toUpperCase()+kind.slice(1)}</h3>
          <div className="co-places">{places.map(p=><PlaceLink key={p.key} place={p}/>)}</div></>}
        {children.total>places.length &&
          <button className="su-text" onClick={()=>browse(true)}>Browse all {number(children.total)+" "+kind} <ChevronRight size={16}/></button>}
      </>}
      <button className="su-text" onClick={()=>browse(false)}><Search size={15}/>Find another place</button>
    </section>
    {(mode==="listing" || mode==="topics" || mode==="thread") && <VoiceGuide/>}
    {following.length>0 && <section className="co-followed">
      <h3><Bell size={16}/>Places you follow</h3>
      <div className="co-places">{following.filter(p=>!p.gone).map(p=><PlaceLink key={p.key} place={p}/>)}</div>
    </section>}
    {mode==="topics" ? <section className="co-rules">
      <h3><BookOpen size={16}/>About these questions</h3>
      <p>Start discussion opens a question with its sources. Draft Q&amp;A adds a short exchange you can edit before publishing.</p>
      <p>Join an existing thread to share local experience. Replies here don’t go to the council.</p>
      <Link href={updatesUrl(place.key)} className="su-text">Browse updates <ChevronRight size={15}/></Link>
    </section> : mode==="updates" ? <section className="co-rules">
      <h3><BookOpen size={16}/>How places match</h3>
      <p>Updates include this place, places within it and wider areas such as the state. A council notice can cover just part of its district.</p>
      <p>Coverage varies by source. Check the original notice for street limits, affected properties and legal dates.</p>
    </section> : <section className="co-rules">
      <h3><BookOpen size={16}/>Community guidelines</h3>
      <p>Keep it local. Ask about the neighbourhood, share first-hand observations and link to sources when you can.</p>
      <p>Protect residents’ privacy. Leave out personal details, photos of people, routines and access information.</p>
      <p>Posts are public opinions. Check the original records before making decisions. Report abuse or private details from the message menu.</p>
    </section>}
  </aside>;
}
