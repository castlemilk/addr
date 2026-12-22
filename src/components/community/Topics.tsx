"use client";

import Link from "next/link";
import { useEffect } from "react";
import { ArrowRight, CircleAlert, MessageCirclePlus, MessagesSquare } from "lucide-react";
import { current, threadUrl, updatesUrl, type TopicPage } from "@/lib/community/model";
import { count } from "@/lib/suburbs/format";
import { useQuery } from "../suburbs/Common";
import Avatar, { Handle } from "./Avatar";
import { DraftButton } from "./Voices";
import { FeedTabs } from "./Places";
import { ThreadLink } from "./Messages";
import { deadline, SourceList } from "./Sources";
import { useSession } from "./client";

export default function Topics({page}:{page:TopicPage}) {
  const {compose,startPost}=useSession();
  const {params,change}=useQuery();
  const place=current(page.location.trail);
  const {prompts,links,partial}=page;
  const filter=params.get("topic")??"";
  const questions=prompts.map(prompt=>{
    const link=links[prompt.sources[0].id];
    return {prompt,link,topic:link?.topic??prompt.topic};
  });
  const choices=Array.from(new Set(questions.map(q=>q.topic)));
  const available=questions.filter(q=>!filter || filter===q.topic);
  const requested=params.get("question");
  const target=available.find(q=>q.prompt.sources[0].id===requested)?.prompt.sources[0].id;
  // The feed arrives after navigation. Bring the source the reader chose
  // into view, without opening a composer or a sign-in dialog.
  useEffect(()=>{
    if (target) document.getElementById("question-"+target)?.focus();
  },[target]);
  return <section className="co-feed" aria-label="Topics">
    <FeedTabs/>
    {requested && !target && <p className="co-fine co-topic-note" role="status">That question is no longer featured. Check the latest sources in{" "}
      <Link href={updatesUrl(place.key)}>Updates</Link>.</p>}
    {partial.length>0 && <p className="co-fine co-topic-note">{page.location.trail[2].label} overlaps {partial.join(" and ")}.
      Each figure covers the whole council area.</p>}
    {page.stale && <div role="status" className="up-alert"><CircleAlert size={16}/><span>Some sources need a refresh.{" "}
      <Link href={updatesUrl(place.key)}>Check updates</Link></span></div>}
    {prompts.length>0 ? <div className="co-stream co-topics">
      <div className="co-topic-controls">
        <span>Questions from recent updates</span>
        <select aria-label="Filter suggested topics" value={filter} onChange={e=>change({topic:e.target.value||null,question:null})}>
          <option value="">All topics</option>
          {choices.map(value=><option key={value}>{value}</option>)}
          {filter && !choices.some(value=>value===filter) && <option>{filter}</option>}
        </select>
      </div>
      {available.map(({prompt,link,topic})=>{
        const source=prompt.sources[0];
        return <article className="co-question" id={"question-"+source.id} tabIndex={-1}
          aria-current={source.id===target ? "true" : undefined} key={source.id}>
          <div className="co-prompt-label">
            <span>{topic}</span>
            {source.closesOn && <strong>{deadline(source)}</strong>}
          </div>
          {link ? <h2><ThreadLink url={threadUrl(link.id)}>{link.title}</ThreadLink></h2> : <h2>{prompt.title}</h2>}
          <SourceList sources={link?.sources??prompt.sources}/>
          <div className="co-prompt-actions">
            {link ? <>
              <div><Avatar member={link.author} size={28}/><Handle member={link.author}/> · {count(link.replies,"reply","replies")}</div>
              <ThreadLink className="co-action" url={threadUrl(link.id)}>Join discussion<ArrowRight size={16}/></ThreadLink>
            </> : <>
              <DraftButton prompt={prompt}/>
              <button type="button" className="co-action" onClick={()=>startPost(prompt)}>
                <MessageCirclePlus size={17}/>Start discussion</button>
            </>}
          </div>
        </article>;
      })}
      {!available.length && <div className="co-empty"><h2>No questions on this topic</h2>
        <button className="su-button" onClick={()=>change({topic:null})}>Show all topics</button></div>}
    </div> : <div className="co-empty co-stream">
      <MessagesSquare size={30}/><h2>No suggested topics yet</h2>
      <p>Questions will appear when relevant updates arrive. You can start a discussion now.</p>
      <button className="su-button" onClick={compose}>Ask a question</button>
    </div>}
  </section>;
}
