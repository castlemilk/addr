"use client";

import Link from "next/link";
import { useLayoutEffect, useState } from "react";
import { CheckCheck, ChevronLeft, ChevronRight, MessageCircle, Search, SlidersHorizontal } from "lucide-react";
import { current, pageSize, placeUrl, sorts, topics, topicsUrl, type Listing } from "@/lib/community/model";
import { SearchBox, useQuery } from "../suburbs/Common";
import { ErrorLine, useAction, useSession } from "./client";
import { Summary } from "./Messages";
import { FeedTabs, Followed, YourTabs } from "./Places";
import Hours from "./Hours";
import Starters from "./Starters";
import Avatar from "./Avatar";

function Empty({view,filtered,clear,past}:{view:string;filtered:boolean;clear:()=>void;past?:()=>void}) {
  const {compose,page:{location:{trail}}}=useSession();
  const place=current(trail);
  if (past) return <div className="co-empty"><h2>No posts on this page</h2><p>Some may have been deleted since you opened the list.</p>
    <button className="su-button" onClick={past}>Back to page 1</button></div>;
  if (filtered) return <div className="co-empty"><Search size={28}/><h2>No matching posts</h2>
    <button className="su-button" onClick={clear}>Clear filters</button></div>;
  const personal=view!=="area";
  const prompt=place.level==="property" ? "Ask about the site, planning controls or streetscape. Keep residents’ details private." :
    place.level==="street" ? "Ask about traffic, street trees or getting around on foot." :
    place.level==="suburb" ? "Ask about local shops, parks or a proposal you’ve seen nearby." :
    "Ask a question, share local news or discuss a change you’d like to see.";
  return <div className="co-empty">
    <div className="co-friends" aria-hidden>
      {[[1,1,0],[0,0,1],[3,4,4]].map(([animal,sky,accessory])=>
        <Avatar member={{name:"",avatar:{animal,sky,accessory}}} size={animal===0 ? 72 : 56} key={animal}/>)}
    </div>
    <h2>{view==="mine" ? "No threads yet" : view==="following" ? "No posts from followed places yet" :
      view==="replies" ? "No replies yet" : "Start the first discussion"}</h2>
    <p>{view==="mine" ? "Threads you start or reply to will appear here." :
      view==="following" ? "Follow a suburb, street or property to see its discussions here." :
      view==="replies" ? "You’ll see replies to your posts and comments here." : prompt}</p>
    {personal ? <Link className="su-button" href="/community">Browse discussions</Link> :
      <><button className="su-button" onClick={compose}><MessageCircle size={16}/>Start a discussion</button>
        <Link className="su-text" href={topicsUrl(place.key)}>Browse suggested topics<ChevronRight size={15}/></Link></>}
  </div>;
}

export default function Feed({page}:{page:Listing}) {
  const {announce}=useSession();
  const {run,pending,error}=useAction();
  const {params,change}=useQuery();
  const place=current(page.location.trail);
  const view=params.get("view")??"area";
  const direct=params.get("only")==="1";
  const offset=Number(params.get("offset")??0);
  const q=params.get("q")??"", topic=params.get("topic")??"";
  const [filters,showFilters]=useState(!!(q||topic));
  useLayoutEffect(()=>{
    const top=window.history.state?.communityScroll;
    if (Number.isFinite(top)) window.scrollTo({top,behavior:"instant"});
  },[]);
  const scope=(patch:Record<string,string|null>)=>change({offset:null,...patch});
  const clear=()=>scope({q:null,topic:null,only:null,sort:null,hour:null});
  const choices=view==="area" && place.level!=="property" && (page.children.total>0 || direct);
  const preview=page.starters && (!page.results.length || page.starters.prompts.length) ? page.starters : undefined;
  const toolbar=!!(page.results.length || !preview || direct || q || topic || offset || filters);
  const label=view==="mine" ? "My threads" : view==="following" ? "Following" : view==="replies" ? "Replies to me" : place.label;
  const go=(n:number)=>{
    change({offset:n||null},undefined,true);
    document.querySelector(".co-feed")?.scrollIntoView({block:"start"});
  };
  return <section className="co-feed" aria-label="Discussions">
    {view!=="area" && <div className="co-title">
      <h1>{label}</h1>
      {view==="replies" && page.unread>0 && <button className="su-button" disabled={pending}
        onClick={()=>run({action:"read",through:page.latestReply},()=>announce("All replies marked as read"))}><CheckCheck size={16}/>Mark all read</button>}
    </div>}
    {view!=="area" && page.me && <YourTabs view={view}/>}
    {(view==="area" || view==="following") && <FeedTabs following={view==="following"}/>}
    <ErrorLine text={error}/>
    {view==="area" && page.hours && <Hours key={place.key} notes={page.hours}/>}
    {view==="following" && <Followed url={placeUrl}/>}
    <div className="co-posts">
      {view!=="replies" && toolbar && <div className="co-sort">
        {choices ? <div className="co-tabs" role="group" aria-label="Location scope">
          <button aria-pressed={!direct} onClick={()=>scope({only:null})}>All posts</button>
          <button aria-pressed={direct} onClick={()=>scope({only:"1"})}>{place.level==="country" ? "National only" :
            place.level==="state" ? place.key+" only" : "This "+place.level+" only"}</button>
        </div> : <strong>Posts</strong>}
        <select aria-label="Sort posts" value={params.get("sort")??"Active"}
          onChange={e=>scope({sort:e.target.value==="Active" ? null : e.target.value})}>
          {sorts.map(value=><option key={value}>{value}</option>)}</select>
        <button type="button" className="su-icon" aria-label="Search and filter posts" aria-expanded={filters} data-active={!!(q||topic)}
          onClick={()=>showFilters(!filters)}><SlidersHorizontal size={17}/></button>
      </div>}
      {filters && view!=="replies" && <div className="co-filters">
        <SearchBox label="Search posts" value={q} placeholder="Search posts" onChange={value=>scope({q:value})}/>
        <select className="su-input" aria-label="Filter by topic" value={topic} onChange={e=>scope({topic:e.target.value})}>
          <option value="">All topics</option>
          {topics.map(value=><option key={value}>{value}</option>)}
        </select>
        <button className="su-text" onClick={clear}>Clear</button>
      </div>}
      {page.results.map(post=><Summary key={post.response?.id??post.id} post={post}/>)}
      {preview && <Starters starters={preview}/>}
      {!page.results.length && !preview?.prompts.length && <Empty view={view} filtered={!!(q||topic||params.has("hour"))} clear={clear} past={offset ? ()=>go(0) : undefined}/>}
      {(page.more || offset>0) && <div className="co-pager">
        <button className="su-text" disabled={!offset} onClick={()=>go(Math.max(0,offset-pageSize))}><ChevronLeft size={16}/>Previous</button>
        <span>Page {Math.floor(offset/pageSize)+1}</span>
        <button className="su-text" disabled={!page.more} onClick={()=>go(offset+pageSize)}>Next<ChevronRight size={16}/></button>
      </div>}
    </div>
  </section>;
}
