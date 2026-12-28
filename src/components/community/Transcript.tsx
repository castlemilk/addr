import type { CSSProperties } from "react";
import { voices, type Member, type Turn } from "@/lib/community/model";
import { Handle, Portrait } from "./Avatar";

// Flatten for display instead of recursively rendering a deeply nested tree.
// Every reply keeps its parent link, even when indentation runs out on a phone.
export function branches<T extends {id:number;parent:number|null;score?:number}>(
  comments:T[],root:number,collapsed=new Set<number>(),order="Oldest"
) {
  type Item={message:T;depth:number;parent?:T;children:T[]};
  const items=new Map<number,Item>();
  const top:T[]=[];
  for (const m of comments) {
    const parent=items.get(m.parent!);
    const item={message:m,depth:parent ? parent.depth+1 : 0,parent:parent?.message,children:[]};
    items.set(m.id,item);
    if (m.parent===root) top.push(m);
    else parent?.children.push(m);
  }
  const compare=(a:T,b:T)=>order==="Top" ? (b.score??0)-(a.score??0) || a.id-b.id :
    order==="Newest" ? b.id-a.id : a.id-b.id;
  const queue=top.sort(compare).reverse();
  const rows:Item[]=[];
  while (queue.length) {
    const m=queue.pop()!;
    const row=items.get(m.id)!;
    rows.push(row);
    if (!collapsed.has(m.id)) queue.push(...row.children.sort(compare).reverse());
  }
  return rows;
}

export function Content({text}:{text:string}) {
  // Keep user input as text. Only http(s) URLs can become outbound links.
  return <p className="co-body" dir="auto">{text.split(/(https?:\/\/[^\s<>"']+)/gi).map((part,i)=>{
    if (i%2===0) return part;
    // A closing bracket belongs to the address only when it was opened there, as in Example_(place).
    let link=part.replace(/[.,;:!?]+$/,"");
    while (link.endsWith(")") && link.split(")").length>link.split("(").length) link=link.slice(0,-1).replace(/[.,;:!?]+$/,"");
    try {
      const url=new URL(link);
      if (url.username || url.password) return part;
      return <span key={i}><a href={url.href} rel="nofollow ugc noopener noreferrer" target="_blank">{link}</a>{part.slice(link.length)}</span>;
    } catch { return part; }
  })}</p>;
}

// A draft's reply numbers are its provisional IDs. A late addition to an
// earlier branch must appear beside its parent, just as it will after saving.
export function DraftAnswers({replies,owner}:{replies:Turn[];owner?:Member}) {
  const rows=branches(replies.map((turn,i)=>({...turn,id:i+1})),0);
  return rows.map(({message,depth,parent})=>{
    const {id,body,persona}=message;
    return <div className="co-answer" key={id} style={{"--level":depth} as CSSProperties}>
      <Portrait persona={persona} size={36}/>
      <div>
        {owner ? <Handle member={{...owner,persona}}/> : <span className="co-author">{voices[persona].name}</span>}
        {parent && <span className="co-to">{owner ? "In reply to " : " to "}{voices[parent.persona].name}</span>}
        {owner ? <Content text={body.trim()}/> : <p dir="auto">{body}</p>}
      </div>
    </div>;
  });
}
