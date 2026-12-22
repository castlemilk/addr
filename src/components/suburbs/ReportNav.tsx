import Link from "next/link";
import {useEffect,useRef,useState} from "react";
import {ArrowUpRight,ChartNoAxesCombined,House,Images,LandPlot,NotebookTabs,Scan,Sun,TreePine} from "lucide-react";
import ui from "./report.module.css";

const sections=[
  {id:"overview",name:"Overview",icon:House},
  {id:"land",name:"Land",icon:LandPlot},
  {id:"value",name:"Value",icon:ChartNoAxesCombined},
  {id:"benchmarks",name:"Nearby",icon:TreePine},
  {id:"roof",name:"Roof & sun",icon:Sun},
  {id:"services",name:"Planning",icon:Scan},
  {id:"observations",name:"Records",icon:NotebookTabs},
];

export default function ReportNav({photos,hasValue,hasBenchmarks,ready}:{
  photos?:string;hasValue:boolean;hasBenchmarks:boolean;ready:boolean;
}) {
  const bar=useRef<HTMLElement>(null);
  const restored=useRef(false);
  const [active,activate]=useState("overview");
  useEffect(()=>{
    // The address and its measured sections arrive after the browser's initial
    // fragment scroll. Restore the deep link once, before the user moves on.
    if (!ready || restored.current) return;
    restored.current=true;
    const hash=window.location.hash.slice(1);
    if (window.scrollY===0 && (hash==="history" || sections.some(s=>s.id===hash))) {
      document.getElementById(hash)?.scrollIntoView({block:"start",behavior:"instant"});
    }
  },[ready]);
  useEffect(()=>{
    const root=bar.current;
    if (!root) return;
    const update=()=>{
      const top=root.getBoundingClientRect().bottom+24;
      let current="overview";
      for (const link of root.querySelectorAll<HTMLAnchorElement>('a[href^="#"]')) {
        if (!link.offsetWidth) continue;
        const id=link.hash.slice(1);
        const section=document.getElementById(id);
        if (section && section.getBoundingClientRect().top<=top) current=id;
      }
      if (window.scrollY>0 && window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-2) current="observations";
      activate(current);
    };
    const observer=new ResizeObserver(update);
    if (root.parentElement) observer.observe(root.parentElement);
    window.addEventListener("scroll",update,{passive:true});
    update();
    return ()=>{
      observer.disconnect();
      window.removeEventListener("scroll",update);
    };
  },[photos,hasValue,hasBenchmarks]);
  useEffect(()=>{
    const nav=bar.current;
    const item=nav?.querySelector<HTMLAnchorElement>('[aria-current="location"]');
    if (!nav || !item) return;
    // Scroll only the tab strip. Moving the page here would fight the reader.
    if (item.offsetLeft<nav.scrollLeft+12 || item.offsetLeft+item.offsetWidth>nav.scrollLeft+nav.clientWidth-16)
      nav.scrollLeft=item.offsetLeft-(nav.clientWidth-item.offsetWidth)/2;
  },[active,photos]);
  return <nav className={ui.nav} aria-label="Report sections" data-combined={!photos} ref={bar}>
    {sections.filter(({id})=>(id!=="value" || hasValue) && (id!=="benchmarks" || hasBenchmarks))
      .map(({id,name,icon:Icon})=><a key={id} href={"#"+id} aria-current={active===id ? "location" : undefined}>
        <Icon size={16} aria-hidden/>{name}
      </a>)}
    {photos && <Link className={ui.shortcut} href={photos} prefetch={false}>
      <Images size={16} aria-hidden/>Photo history<ArrowUpRight size={15} aria-hidden/>
    </Link>}
  </nav>;
}
