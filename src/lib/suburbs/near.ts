import type { DatabaseSync } from "node:sqlite";
import { damerauLevenshtein } from "../address-terms";
import { publicMode } from "../public/mode";
import { councils } from "../council/read";
import { councilPath } from "../council/links";
import { snapshot,suburbByCode,words } from "./database";
import { states,type CouncilMatch,type Suburb } from "./types";

type Name={sal:string;state:string;name:string;people:number};
// Read once for an installed release, so a misspelt name doesn't read every summary again.
const names=new WeakMap<DatabaseSync,Name[]>();
function every(db:DatabaseSync) {
  let list=names.get(db);
  if (!list) names.set(db,list=db.prepare("SELECT sal,state,name,population FROM locality ORDER BY sal").all().map(row=>
    ({sal:String(row.sal),state:String(row.state),name:words(String(row.name)),people:Number(row.population ?? 0)})));
  return list;
}

/** Suburbs spelt almost like this, the closest first. For a search that found nothing, so it never stands in for a real match. */
export function nearSuburbs(query:string,limit=4):Suburb[] {
  const parts=words(query).split(" ").filter(part=>!/^\d+$/.test(part)),state=parts.length>1 ? states.find(s=>s.toLowerCase()===parts.at(-1)) : undefined;
  const term=(state ? parts.slice(0,-1) : parts).join(" ");
  // Short names are one letter from many others, so a guess there says little.
  if (term.length<4 || term.length>60) return [];
  const edits=term.length>=8 ? 2 : 1,{db}=snapshot();
  return every(db).flatMap(place=>{
    if ((state && place.state!==state) || Math.abs(place.name.length-term.length)>edits) return [];
    const away=damerauLevenshtein(term,place.name);
    return away>0 && away<=edits ? [{...place,away}] : [];
  }).sort((a,b)=>a.away-b.away || b.people-a.people || a.sal.localeCompare(b.sal)).slice(0,limit).map(place=>suburbByCode(db,place.sal));
}

const kinds=/\b(?:(?:city|shire|town|municipality|rural city|borough) of|(?:city |shire |town |regional |rural city |municipal |district )?council|shire)\b/g;

/** Councils by name, for the same search that finds suburbs. The public site has no council pages. */
export function councilMatches(query:string,limit=3):CouncilMatch[] {
  if (publicMode()) return [];
  const asked=words(query),said=kinds.test(asked);
  kinds.lastIndex=0;
  const parts=asked.replace(kinds," ").split(" ").filter(Boolean),state=parts.length>1 ? states.find(s=>s.toLowerCase()===parts.at(-1)) : undefined;
  const term=(state ? parts.slice(0,-1) : parts).join(" ");
  if (term.length<3 || /\d/.test(term)) return [];
  return councils().flatMap(c=>{
    const name=words(c.name);
    return (!state || c.state===state) && (" "+name).includes(" "+term) ?
      [{name:c.name,state:c.state,suburbs:c.suburbs,path:councilPath(c),code:c.code,exact:said || name===term}] : [];
  }).sort((a,b)=>Number(words(b.name)===term)-Number(words(a.name)===term) || a.name.localeCompare(b.name,"en-AU")).slice(0,limit);
}
