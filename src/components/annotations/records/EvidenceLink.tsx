"use client";

import { useEffect, useState } from "react";
import { ArrowUpRight, Link2, Search, X } from "lucide-react";
import { api, apiError } from "../../../lib/annotations/api";
import type { Item, Project } from "../../../lib/annotations/model";
import { factProject, suburbProject, type Observation } from "../../../lib/records/types";

type Link = NonNullable<Observation["reference"]>;
const url = (item:Link) => "?"+new URLSearchParams({project:item.projectId,item:item.id});

export default function EvidenceLink({value,query,change}:{value?:Link;query:string;change?:(link?:Link)=>void}) {
  const [open,setOpen] = useState(false);
  const [latest,setLatest] = useState<Item>();
  const [problem,setProblem] = useState("");
  useEffect(() => {
    if (!value) return;
    let active = true;
    api.item(value.id).then(v=>{if(active)setLatest(v.item);},() => {if(active)setProblem("Original unavailable. Check this link before approving.");});
    return () => {active=false;};
  },[value]);
  const different = latest?.id === value?.id && value && latest && latest.revision !== value.revision;
  return <div className="pr-link">
    {value && <>
      <a href={url(value)} target="_blank" rel="noreferrer"><Link2 size={14}/>{value.title} · r{value.revision}<ArrowUpRight size={13}/></a>
      {change && <button className="fw-icon-button" type="button" aria-label="Remove evidence link" onClick={()=>change()}><X size={14}/></button>}
      {different && <small>The original is now at r{latest.revision}. The check cites r{value.revision}.</small>}
      {problem && <small>{problem}</small>}
    </>}
    {change && <button type="button" className="fw-text-button" onClick={()=>setOpen(!open)}>
      {open ? "Close item search" : value ? "Change evidence link" : "Link a Fieldwork item"}
    </button>}
    {open && change && <FindItem query={query} initial={value?.projectId} choose={ref=>{change(ref);setOpen(false);setProblem("");}}/>}
  </div>;
}

function FindItem({query,initial,choose}:{query:string;initial?:string;choose:(ref:Link)=>void}) {
  const [projects,setProjects] = useState<Project[]>();
  const [project,setProject] = useState(initial ?? "");
  const [search,setSearch] = useState(query);
  const [data,setData] = useState<{items:Item[];key:string;next?:string}>();
  const [error,setError] = useState("");
  useEffect(() => {
    let active = true;
    api.projects().then(result => {
      if (!active) return;
      const list = result.projects.filter(p=>p.id!==factProject && p.id!==suburbProject);
      setProjects(list);
      if (!initial || !list.some(p=>p.id===initial)) setProject(list[0]?.id ?? "");
    },err=>{if(active)setError(apiError(err,"read"));});
    return () => {active=false;};
  },[initial]);
  const key = project+"\n"+search;
  useEffect(() => {
    if (!project) return;
    let active = true;
    const timer = setTimeout(() => {
      api.items(project,"",search.trim(),10,{summary:true}).then(result => {
        if (active) {setData({key,items:result.items,next:result.nextCursor});setError("");}
      },err=>{if(active)setError(apiError(err,"read"));});
    },180);
    return () => {active=false;clearTimeout(timer);};
  },[key,search,project]);
  if (!projects) return <p role="status">{error || "Loading projects…"}</p>;
  if (!projects.length) return <p>No other projects in this workspace yet.</p>;
  return <div className="pr-link-picker">
    <select aria-label="Evidence project" value={project} onChange={e=>setProject(e.target.value)}>
      {projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
    </select>
    <label className="pr-input"><Search size={14}/><input type="search" aria-label="Search Fieldwork items" placeholder="Search item titles"
      value={search} onChange={e=>setSearch(e.target.value)}/></label>
    {error ? <small role="alert">{error}</small> : data?.key!==key ? <small>Finding items…</small> : !data.items.length ?
      <small>No match in this project. Try a shorter title.</small> : <>
      {data.items.map(item=><div key={item.id}>
        <a target="_blank" rel="noreferrer" href={url(item)}>{item.title} · r{item.revision}<ArrowUpRight size={13}/></a>
        <button type="button" className="fw-button" onClick={()=>choose({id:item.id,title:item.title,projectId:item.projectId,revision:item.revision})}>Link</button>
      </div>)}
      {data.next && <button className="fw-text-button" onClick={async () => {
        try {
          const more = await api.items(project,data.next,search.trim(),10,{summary:true});
          setData(old=>old?.key===key ? {key,items:[...data.items,...more.items],next:more.nextCursor} : old);
        } catch(err) {setError(apiError(err,"read"));}
      }}>More items</button>}
    </>}
  </div>;
}
