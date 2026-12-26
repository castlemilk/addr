import { Fragment } from "react";
import { creditsFor,licences,type Found } from "@/lib/council/credits";
import ui from "./sections.module.css";

const away={target:"_blank",rel:"noreferrer"};
/** The people whose work one part of the page rests on, in the words each licence asks for. */
export default function Credits({of,found}:{of:string[];found:Found[]}) {
  const list=creditsFor(of,found);
  if (!list.length) return null;
  return <p className={ui.credits}><b>{list.length===1 ? "Source" : "Sources"}</b> {list.map(({who,what,licence,url},i)=><Fragment key={who+licence}>{i>0 && "; "}{url ? <a href={url} {...away}>{who}</a> : who}{what && ": "+what}{licence && <>, {licences[licence] ? <a href={licences[licence]} {...away}>{licence}</a> : licence}</>}</Fragment>)}. Grouped by addr.</p>;
}
