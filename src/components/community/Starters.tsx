"use client";

import Link from "next/link";
import { useState } from "react";
import { ChevronDown, ChevronRight, MessageCircle, Paperclip, PenLine } from "lucide-react";
import { count } from "@/lib/suburbs/format";
import { buildDialogue, localDialogues, type Dialogue } from "@/lib/community/dialogue";
import { current, topicsUrl, updatesUrl, voices, type Listing } from "@/lib/community/model";
import { useSession } from "./client";
import { DraftAnswers } from "./Transcript";
import { Portrait } from "./Avatar";
import { SourceList } from "./Sources";

export function Starter({idea}:{idea:Dialogue}) {
  const {startPost}=useSession();
  const [expanded,show]=useState(false);
  const [sources,inspect]=useState(false);
  const {persona,topic,replies}=idea;
  const faces=[...new Set(replies.slice(1).map(r=>r.persona))];
  return <article className="co-starter">
    <div className="co-byline">
      <Portrait persona={persona} size={44}/>
      <span className="co-author">{voices[persona].name}</span>
      <span className="co-draft-label">Q&amp;A preview</span>
      <span className="co-category" data-topic={topic}>{topic}</span>
    </div>
    <h2><button type="button" aria-expanded={expanded} onClick={()=>show(!expanded)}>{idea.title}</button></h2>
    <p className="co-lead">{idea.body}</p>
    <DraftAnswers replies={expanded ? replies : replies.slice(0,1)}/>
    {sources && <SourceList sources={idea.sources}/>}
    <div className="co-starter-tools">
      <button type="button" className="co-expand" onClick={()=>show(!expanded)} aria-expanded={expanded}>
        {!expanded && <span className="co-stack" aria-hidden>
          {faces.map(v=><Portrait key={v} persona={v} size={26}/>)}
        </span>}
        {expanded?"Show less":count(replies.length-1,"more reply","more replies")}<ChevronDown size={14}/>
      </button>
      {idea.sources.length>0 && <button type="button" className="co-action" onClick={()=>inspect(!sources)}
        aria-expanded={sources}><Paperclip size={15}/>{count(idea.sources.length,"source")}</button>}
      <button type="button" className="co-action co-use" onClick={()=>startPost(idea)}><PenLine size={15}/>Edit Q&amp;A</button>
    </div>
  </article>;
}

export default function Starters({starters}:{starters:NonNullable<Listing["starters"]>}) {
  const {page:{location}}=useSession();
  const key=current(location.trail).key;
  const ideas=starters.prompts.length ? starters.prompts.map(p=>buildDialogue(p,location.trail)) : localDialogues(location);
  return <div className="co-starters" aria-label="Unpublished Q&A previews">
    {starters.stale && <p className="co-fine up-alert">Some updates need a refresh. <Link href={updatesUrl(key)}>Check sources</Link></p>}
    {ideas.map(idea=><Starter key={idea.sources[0]?.id??idea.title} idea={idea}/>)}
    {!!starters.prompts.length && <Link className="co-more-topics" href={topicsUrl(key)}>
      <MessageCircle size={17}/>More questions from local updates<ChevronRight size={16}/>
    </Link>}
  </div>;
}
