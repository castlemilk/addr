"use client";

import { useEffect, useMemo, useState, type CSSProperties } from "react";
import { CircleMinus, CirclePlus, MessageCircle, Reply as ReplyIcon } from "lucide-react";
import { count } from "@/lib/suburbs/format";
import { threadUrl, voices, type Conversation, type Message } from "@/lib/community/model";
import { Failure } from "../suburbs/Common";
import { SourceList } from "./Sources";
import { Actions, Byline, ThreadPlace } from "./Messages";
import { branches, Content } from "./Transcript";
import { Reply, type ReplyDraft } from "./Compose";
import { request, useSession } from "./client";

function linkedReply() {
  const value=Number(window.location.hash.match(/^#reply-(\d+)$/)?.[1]);
  return Number.isSafeInteger(value) ? value : 0;
}

function useReplies(page:Conversation,reload:()=>void) {
  const [last,setLast]=useState(0);
  const [anchor,focus]=useState(linkedReply);
  const [extra,update]=useState<{source:Conversation;comments:Message[];more:boolean;error?:string}>();
  // On refresh keep the previously loaded branch mounted until every visible
  // page has refreshed. Otherwise a vote on page 3 jumps back to page 1.
  const saved=extra?.source.me?.name===page.me?.name ? extra : undefined;
  const shown=saved?.source===page ? saved : page;
  const tail=shown.comments.at(-1)?.id??0;
  const error=saved?.source===page ? saved.error : undefined;
  const through=Math.max(last,saved?.comments.at(-1)?.id??0,anchor<=page.lastReplyId ? anchor : 0);
  const pending=shown.more && tail<through && !error;
  const comments=pending && saved ? saved.comments : shown.comments;
  useEffect(()=>{
    if (!pending) return;
    const abort=new AbortController();
    async function extend() {
      let rows=shown.comments;
      let after=tail;
      let more=true;
      try {
        while (more && after<through) {
          const data=await request<Conversation>("/api/community?thread="+page.post.id+"&after="+after,{signal:abort.signal});
          if (abort.signal.aborted) return;
          if (data.me?.name!==page.me?.name) {reload();return;}
          rows=rows.concat(data.comments);
          more=data.more;
          after=rows.at(-1)?.id??0;
        }
        update({source:page,comments:rows,more});
      } catch {
        if (!abort.signal.aborted) update({source:page,comments:rows,more:true,error:"Couldn’t load more replies."});
      }
    }
    void extend();
    return ()=>abort.abort();
  },[pending,shown.comments,page,tail,through,reload]);
  useEffect(()=>{
    if (!anchor) return;
    const target=document.getElementById("reply-"+anchor);
    if (target) {
      target.scrollIntoView({block:"center"});
      target.focus({preventScroll:true});
      const finish=window.setTimeout(()=>focus(0),3000);
      return ()=>clearTimeout(finish);
    }
  },[anchor,comments]);
  return {comments,anchor,focus,pending,error,more:shown.more,moreReplies:()=>{
    setLast(tail+1);
    update({source:page,comments,more:true});
  },jump:(id:number)=>{
    window.history.replaceState({communityFeed:window.history.state?.communityFeed},"",threadUrl(page.post.id,id));
    focus(id);
  }};
}

export default function Thread({page}:{page:Conversation}) {
  const {post}=page;
  const {account,reload}=useSession();
  const [target,select]=useState<number>();
  // Keep unfinished replies in this thread only. Blur captures a draft before
  // another branch opens without redrawing every message on each keystroke.
  const [drafts,remember]=useState<Record<string,ReplyDraft|undefined>>({});
  const [collapsed,change]=useState(new Set<number>());
  const [order,sort]=useState("Oldest");
  const {comments,anchor,focus,more,moreReplies,pending,error,jump}=useReplies(page,reload);
  useEffect(()=>{
    // Pasting another reply link into the same tab changes only the fragment.
    // Refresh before locating a reply another member may just have written.
    const navigate=()=>{
      const id=linkedReply();
      if (!id) return;
      change(new Set());
      focus(id);
      reload();
    };
    window.addEventListener("hashchange",navigate);
    return ()=>window.removeEventListener("hashchange",navigate);
  },[focus,reload]);
  const rows=useMemo(()=>branches(comments,post.id,collapsed,order),[comments,post.id,collapsed,order]);
  function toggle(id:number) {
    const set=new Set(collapsed);
    if (set.has(id)) set.delete(id); else set.add(id);
    change(set);
  }
  function open(id:number) {
    if (!page.me) account("join",()=>select(id));
    else select(id);
  }
  function form(message:Message) {
    const key=page.me?.name+":"+message.id;
    // The message can be deleted while someone is answering it. Their words stay until they take them or discard them.
    const closed=!!(message.removed || post.removed);
    if (target!==message.id || (closed && !drafts[key]?.body.trim())) return null;
    const save=(draft?:ReplyDraft)=>remember(prev=>({...prev,[key]:draft}));
    return <Reply key={key} thread={post.id} target={message} closed={closed} initial={drafts[key]} save={save}
      close={()=>{save();select(undefined);}} posted={id=>{
      if (collapsed.has(message.id)) toggle(message.id);
      jump(id);
    }}/>;
  }
  return <section className="co-thread">
    <article className="co-original">
      <Byline message={post}><ThreadPlace post={post}/></Byline>
      {!post.author && <ThreadPlace post={post}/>}
      <h1 dir="auto">{post.title}</h1>
      {post.body && <Content text={post.body}/>}
      {post.sources && <SourceList sources={post.sources} mode="posted"/>}
      <Actions message={post} thread={post.id}>
        <button className="co-action" onClick={()=>open(post.id)}><MessageCircle size={16}/>Reply</button>
      </Actions>
    </article>
    <div className="co-replies-head">
      <h2>{count(post.replies,"reply","replies")}</h2>
      {comments.length>1 && <select aria-label="Order replies" value={order} onChange={e=>sort(e.target.value)}>
        <option>Oldest</option><option>Newest</option><option>Top</option>
      </select>}
    </div>
    {form(post) ?? (!post.removed &&
      <button className="co-write" type="button" onClick={()=>open(post.id)}>Write a reply… <ReplyIcon size={17}/></button>)}
    {rows.map(({message:m,depth,parent,children})=>{
      const folded=collapsed.has(m.id);
      return <article key={m.id} id={"reply-"+m.id} tabIndex={-1} className="co-reply" data-focus={anchor===m.id}
        style={{"--depth":Math.min(depth,5)} as CSSProperties} data-nested={!!depth} data-flat={depth>5}>
        <div className="co-branch">
          {children.length>0 && <button aria-expanded={!folded} aria-label={folded?"Expand replies":"Collapse replies"}
            onClick={()=>toggle(m.id)}>
            {folded ? <CirclePlus size={17}/> : <CircleMinus size={17}/>}
          </button>}
        </div>
        <div className="co-reply-inner">
          <Byline message={m} owner={post.author}/>
          {parent && <a className="co-parent" href={"#reply-"+parent.id} onClick={e=>{e.preventDefault();jump(parent.id);}}>
            <ReplyIcon size={13}/> {parent.author ? "In reply to "+(parent.author.persona ?
              voices[parent.author.persona].name : "@"+parent.author.name) : "Parent reply"}</a>}
          {m.body && <Content text={m.body}/>}
          <Actions message={m} thread={post.id}>
            {!post.removed && <button className="co-action" onClick={()=>open(m.id)}><ReplyIcon size={16}/>Reply</button>}
          </Actions>
          {folded && <button className="su-text" onClick={()=>toggle(m.id)}>Show replies</button>}
          {form(m)}
        </div>
      </article>;
    })}
    {error && <Failure message={error} retry={moreReplies}/>}
    {more && !error && <button className="su-button" disabled={pending} onClick={moreReplies}>{pending ? "Loading…" : "Load more replies"}</button>}
  </section>;
}
