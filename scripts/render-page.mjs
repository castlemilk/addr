// Renders a page component to HTML with made-up evidence, for the page tests. Nothing is
// fetched: `evidence(url)` answers every read, and an undefined answer is a read that found nothing.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import path from "node:path";
import { build } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const shims={
  "next/link":`import React from "react";export default ({prefetch,...p})=>React.createElement("a",p)`,
  "next/image":`import React from "react";export default ({src,alt})=>React.createElement("img",{src,alt})`,
  "next/dynamic":`export default ()=>()=>null`,
  "next/navigation":`export const useSearchParams=()=>new URLSearchParams(globalThis.pageQuery);export const useRouter=()=>({});export const usePathname=()=>"/"`,
  "next/font/google":`const font=()=>({variable:"font"});export const Funnel_Display=font,Funnel_Sans=font`,
  evidence:`export class EvidenceRequestError extends Error {};export const requestEvidence=async()=>({});
    export const useEvidence=url=>({data:url && globalThis.pageEvidence(url),pending:false,error:null,retry(){}})`,
};

/** `site:"public"` renders the page as a public build would, with its held parts swapped out. */
export async function page(file,name="default",{site}={}) {
  const open=site==="public";
  const {outputFiles}=await build({entryPoints:[file],bundle:true,write:false,platform:"node",format:"cjs",
    packages:"external",jsx:"automatic",define:{"process.env.NEXT_PUBLIC_ADDR_PUBLIC":JSON.stringify(open ? "1" : "")},alias:{"@":path.resolve("src")},outfile:"page.cjs",external:["/addr/*"],
    loader:{".module.css":"local-css",".css":"empty"},plugins:[{name:"shims",setup(b) {
      if (open) b.onResolve({filter:/^@\/components\/public\/(?:held|shell)$/},({path:id})=>({path:path.resolve(id.replace("@/","src/")+".public.tsx")}));
      b.onResolve({filter:/^next\//},({path:id})=>({path:id,namespace:"shim"}));
      b.onResolve({filter:/evidence-client$/},()=>({path:"evidence",namespace:"shim"}));
      // Community reads go through its own hook, so the first render would only ever show it loading.
      b.onLoad({filter:/components\/community\/client\.tsx$/},({path:file})=>({loader:"tsx",contents:readFileSync(file,"utf8")
        .replace("export function useRead<T>(","export const useRead=(url:string)=>({data:url && globalThis.pageEvidence(url),pending:false,reload(){}}) as any;\nfunction liveRead<T>(")}));
      // What a browser would have stored. A test sets it, and without it nothing is saved.
      const swap=(filter,...pairs)=>b.onLoad({filter},({path:file})=>({loader:file.endsWith("x") ? "tsx" : "ts",
        contents:pairs.reduce((text,[from,to])=>text.replace(from,()=>to),readFileSync(file,"utf8"))}));
      swap(/suburbs\/Saved\.tsx$/,["read,()=>null)","read,()=>(globalThis as any).pageSaved??null)"]);
      swap(/brief\/useWeek\.ts$/,['()=>"")','()=>(globalThis as any).pageToday??"")'],["export function useWeek(",
        "export const useWeek=(_on:boolean,_day:string):any=>({gone:[],...((globalThis as any).pageWeek??{places:[],weeks:[],pending:false,failed:0,reload(){}})});\nfunction liveWeek("]);
      // Whether the page is open on the computer that runs addr.
      swap(/sites\/FloodMaps\.tsx$/,["()=>false)","()=>!!(globalThis as any).pageHere)"]);
      b.onLoad({filter:/.*/,namespace:"shim"},({path:id})=>({contents:shims[id],loader:"js",resolveDir:process.cwd()}));
    }}]});
  const out={exports:{}};
  new Function("module","exports","require",outputFiles.find(f=>f.path.endsWith(".cjs")).text)(out,out.exports,createRequire(import.meta.url));
  return (props,evidence)=>{
    globalThis.pageEvidence=evidence;
    const html=renderToStaticMarkup(createElement(out.exports[name],props));
    const broken=/.{0,60}(?:NaN|undefined|Infinity|\[object).{0,40}/.exec(html);
    if (broken) throw Error("A broken figure reached the page: "+broken[0]);
    return html;
  };
}
