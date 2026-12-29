"use client";

import Link from "next/link";
import BriefLink from "../brief/BriefLink";
import { useSearchParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Bell, ChevronDown, MessageSquare, MessagesSquare, PenLine, RefreshCw, Search } from "lucide-react";
import { forgetPosts } from "@/lib/community/unfinished";
import { current, placeUrl, type CommunityPage } from "@/lib/community/model";
import { updateKeys } from "@/lib/updates/model";
import { subset } from "@/lib/suburbs/links";
import { Back, Failure, Loading, Shell } from "../suburbs/Common";
import { Session, useRead, useSession } from "./client";
import Avatar from "./Avatar";
import Masthead from "../suburbs/Masthead";
import Profile from "./Profile";
import Feed from "./Feed";
import Thread from "./Thread";
import { Compose, type PostDraft } from "./Compose";
import Updates, { UpdateSources } from "./Updates";
import Topics from "./Topics";
import { Follow, LocationDialog, Nearby, Sidebar, Trail } from "./Places";

function Tools({browse,pending}:{browse:()=>void;pending:boolean}) {
  const {page:{me,unread},account,reload}=useSession();
  const params=useSearchParams();
  const view=params.get("view");
  return <div className="co-tools">
    <button className="co-locate" aria-label="Find a community" onClick={browse}><Search size={17}/><span>Find a community</span></button>
    <button className="su-icon" onClick={reload} disabled={pending} aria-label={view==="updates" ? "Refresh updates" : view==="topics"?"Refresh topics":"Refresh discussions"}><RefreshCw size={16}/></button>
    {me ? <>
      <nav aria-label="Your community">
        <Link href="/community?view=following" title="Following" aria-current={view==="following" || params.get("following")==="1" ? "page" : undefined}><Bell size={17}/><span>Following</span></Link>
        <Link href="/community?view=mine" title="My threads" aria-current={view==="mine"?"page":undefined}><MessagesSquare size={17}/><span>My threads</span></Link>
        <Link href="/community?view=replies" title="Replies" aria-current={view==="replies"?"page":undefined}><MessageSquare size={17}/><span>Replies</span>
          {unread>0 && <strong aria-label={unread+" unread"}>{unread>99?"99+":unread}</strong>}</Link>
      </nav>
      <button className="co-account" aria-label={"Profile for @"+me.name} onClick={()=>account("edit")}>
        <Avatar member={me} size={38}/><span>@{me.name}</span><ChevronDown size={14}/></button>
    </> : <div className="co-guest">
      <button className="su-text" onClick={()=>account("login")}>Sign in</button>
      <button className="su-button su-primary" onClick={()=>account("join")}>Join</button>
    </div>}
  </div>;
}

function Frame({tools,children,briefPlace}:{tools?:ReactNode;children:ReactNode;briefPlace?:string}) {
  return <Shell active="Community" briefPlace={briefPlace} search={false}>
    {tools && <div className="su-width co-bar">{tools}</div>}
    <main className="su-width co">{children}</main>
  </Shell>;
}

function Top() {
  const {page,compose}=useSession();
  const place=current(page.location.trail);
  const suburb=page.location.trail[2];
  return <Masthead scene={page.location.landscape} sal={suburb?.key} className="co-hero"
    title={place.label} path={<Trail ancestors/>} text={place.level==="property" ? "Ask about this address, and keep residents’ details private." :
      "What people are asking, and what’s changing here."}>
    <div className="co-buttons">
      <button type="button" className="su-button su-primary" onClick={compose}><PenLine size={16}/>New post</button>
      <Follow/>
      {suburb && <BriefLink place={place.key}/>}
      {page.mode==="updates" && <UpdateSources page={page}/>}
    </div>
  </Masthead>;
}

function ThreadBack({place}:{place:string}) {
  const [feed]=useState(()=>window.history.state?.communityFeed);
  if (typeof feed!=="string" || (feed && !feed.startsWith("?"))) {
    return <Back href={placeUrl(place)}>Back to discussions</Back>;
  }
  const from=new URLSearchParams(feed).get("view");
  const label=from==="topics"?"topics":from==="updates"?"updates":"discussions";
  return <Link className="su-back" href={"/community"+feed} prefetch={false} onNavigate={event=>{
    event.preventDefault();
    window.history.back();
  }}><ArrowLeft size={15}/>Back to {label}</Link>;
}

type Dialog="post"|"browse"|"search"|"join"|"login"|"edit";
function Board({page,pending,reload,failed}:{page:CommunityPage;pending:boolean;reload:()=>void;failed?:string}) {
  const [dialog,open]=useState<Dialog>();
  const [initial,setInitial]=useState<PostDraft>();
  const [round,again]=useState(0);
  const after=useRef<((name:string)=>void)|undefined>(undefined);
  const router=useRouter();
  const params=useSearchParams();
  const personal=page.mode!=="thread" && page.mode!=="topics" && (params.get("view")==="updates" ?
    params.get("following")==="1" : params.has("view") && params.get("view")!=="area");
  const [notice,setNotice]=useState("");
  const timer=useRef<ReturnType<typeof setTimeout>>(undefined);
  const announce=useCallback((text:string)=>{
    setNotice(text);
    clearTimeout(timer.current);
    timer.current=setTimeout(()=>setNotice(""),3000);
  },[]);
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  const account=useCallback((mode:"join"|"login"|"edit",next?:(name:string)=>void)=>{
    after.current=next;
    open(mode);
  },[]);
  const close=()=>{
    after.current=undefined;
    open(undefined);
  };
  const startPost=useCallback((draft?:PostDraft)=>{
    setInitial(draft);
    if (page.me) open("post");
    else account("join",()=>open("post"));
  },[page.me,account]);
  const compose=useCallback(()=>startPost(),[startPost]);
  const key=current(page.location.trail).key;
  const session=useMemo(()=>({page,reload,account,compose,startPost,announce}),[page,reload,account,compose,startPost,announce]);
  return <Session.Provider value={session}>
    <Frame tools={<Tools browse={()=>open("search")} pending={pending}/>}
      briefPlace={!personal && page.location.trail[2] ? key : undefined}>
    {!personal && page.mode!=="thread" && <><Top/><Nearby/></>}
    <div className="co-layout" data-tone={page.mode==="thread" ? undefined : "tint"}>
      <div className="co-main" aria-busy={pending}>
        {failed && <Failure message={"This page couldn’t refresh. "+failed} retry={reload}/>}
        {personal ? <Back href="/community">All communities</Back> : page.mode!=="thread" &&
          <h2 className="co-heading">{page.mode==="updates" ? "What’s changing here" : page.mode==="topics" ? "Something to talk about" : "What people are talking about"}</h2>}
        {page.mode==="thread" ? <>
          <div className="co-thread-tools"><ThreadBack place={key}/><Trail/></div>
          <Thread page={page}/>
        </> : personal && !page.me ? <section className="co-empty">
          <h1>Sign in to view {params.get("view")==="replies" ? "your replies" :
            params.get("view")==="mine" ? "your threads" : "places you follow"}</h1>
          <button className="su-button su-primary" onClick={()=>account("login")}>Sign in</button>
        </section> : page.mode==="updates" ? <Updates page={page}/> :
          page.mode==="topics" ? <Topics page={page}/> : <Feed page={page}/>}
      </div>
      <Sidebar browse={within=>open(within?"browse":"search")}/>
    </div>
    {(dialog==="join" || dialog==="login" || dialog==="edit") && <Profile mode={dialog} close={close}
      signedOut={()=>{forgetPosts();close();if (personal) router.replace("/community");}}
      done={name=>{
        const next=after.current;
        close();
        next?.(name);
      }}/>}
    {dialog==="post" && page.me && <Compose key={round} close={close} initial={initial} restart={()=>again(round+1)}/>}
    {(dialog==="browse" || dialog==="search") && <LocationDialog within={dialog==="browse"} close={close}/>}
    <div role="status" className="co-toast">{notice}</div>
    </Frame>
  </Session.Provider>;
}

function Data({query}:{query:string}) {
  const view=new URLSearchParams(query).get("view");
  const updates=view==="updates";
  const result=useRead<CommunityPage>("/api/community?"+query,true);
  const guest=useRead<CommunityPage>(result.status===401 ? "/api/community" : "");
  const {data,error}=result.status===401 ? guest : result;
  const {pending,reload}=result;
  useEffect(()=>{
    const resume=()=>{if (document.visibilityState==="visible" && !document.querySelector(".co-modal[open]")) reload();};
    document.addEventListener("visibilitychange",resume);
    return ()=>document.removeEventListener("visibilitychange",resume);
  },[reload]);
  if (data) return <Board page={data} pending={pending} reload={reload} failed={error}/>;
  if (error) return <Frame><div className="co-unavailable">
    <Back href="/community">All communities</Back>
    <h1>{updates?"Updates":view==="topics"?"Topics":"Community"}</h1><Failure message={error} retry={result.status===401 ? guest.reload : reload}/></div></Frame>;
  return <Frame><div className="co-unavailable"><div className="co-hero co-skeleton" aria-hidden/>
    <Loading text={updates?"Opening updates…":view==="topics"?"Opening topics…":"Opening discussions…"}/></div></Frame>;
}

export default function Community() {
  const params=useSearchParams();
  const query=subset(params,params.get("view")==="updates" ? ["view",...updateKeys] : params.get("view")==="topics" ? ["view","place"] :
    ["thread","place","view","q","sort","topic","offset","only","hour"]);
  const target=subset(params,["thread","place","view","following"]).toString();
  if (!query.has("thread") && (query.get("view")??"area")==="area") query.set("starters","1");
  return <Data key={target} query={query.toString()}/>;
}
