"use client";

import { useMemo,useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { facetLoops,meshFolds,type FoldKind,type RoofModel } from "@/lib/sites/roof";
import { count,unit } from "@/lib/suburbs/format";
import RoofLines from "../views/RoofLines";
import ui from "./report.module.css";
import shared from "./figures.module.css";

const kinds:[FoldKind,string,string][]=[
  ["ridge","Ridges","Level lines along the top"],["hip","Hips","Where two slopes turn a corner"],
  ["valley","Valleys","Where two slopes meet and leaves collect"],["eave","Gutter edges","Level edges at the bottom of a slope"],["edge","Gable ends","Sloping edges at the side"],
];

/** The lines of this address's own roof model, with the length of each kind. Only for a roof with a height estimate. */
export default function RoofShape({model,name}:{model:RoofModel;name:string}) {
  const [on,choose]=useState<FoldKind>();
  const {rings,folds}=useMemo(()=>({
    rings:facetLoops(model).map(loops=>[...loops].sort((a,b)=>b.length-a.length)[0].map(i=>model.points[i])),
    folds:meshFolds(model),
  }),[model]);
  const rows=kinds.map(([kind,label,text])=>{
    const own=folds.filter(f=>f.kind===kind);
    return {kind,label,text,lines:own.length,length:own.reduce((sum,f)=>sum+f.length,0)};
  }).filter(row=>row.lines>0);
  if (!rows.length) return null;
  return <div className={shared.pair+" "+ui.shape}>
    <div className="su-screen"><RoofLines label={"The lines of the roof at "+name+", from above"} faces={rings} lit={()=>false}
      folds={folds.map(f=>({...f,length:Math.round(f.length*10)/10}))} faint={i=>on!=null && folds[i].kind!==on}/></div>
    <div><h3>The lines of the roof</h3>
      <dl className={ui.lines}>{rows.map(row=><div key={row.kind} data-on={row.kind===on}>
        <dt><button type="button" className="su-screen" aria-pressed={row.kind===on} onClick={()=>choose(row.kind===on ? undefined : row.kind)}>{row.label}</button><span className={ui.printed}>{row.label}</span><small>{row.text}</small></dt>
        <dd>{unit(row.length," m")}<small>{count(row.lines,"line")}</small></dd></div>)}</dl>
      <p className="su-meta">Lengths follow the slope of the model, and heights are estimates.</p>
      <Link className="su-text su-screen" href="/measured" prefetch={false}>How a roof gets measured <ArrowRight size={16} aria-hidden/></Link></div>
  </div>;
}
