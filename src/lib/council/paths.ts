import { COMPARE,councilPath,COUNCILS } from "./links";
import { lensOf,measures } from "./lenses";
import { writeFilter,type Filter } from "./model";

type Query={get(name:string):string|null};
const kept=["where","own"];
const link=(path:string,parts:(string|false|null|undefined)[])=>{const query=parts.filter(Boolean);return path+(query.length ? "?"+query.join("&") : "");};
const carry=(params?:Query|null)=>kept.flatMap(name=>{const value=params?.get(name);return value ? [name+"="+encodeURIComponent(value).replace(/%2C/g,",").replace(/%3A/g,":")] : [];});
const beside=(keys:string[])=>keys.length>0 && "with="+keys.join(",");

/** One council, one lens. The lens is a page of its own, and the measure in it, the filters and any councils beside it follow in the query. */
export const lensPath=(c:{state:string;slug:string},lens:string,{by,where,own,others=[]}:{by?:string;where?:Filter[];own?:boolean;others?:string[]}={})=>
  link(councilPath(c)+"/"+lens,[beside(others),by && "by="+by,!!where?.length && "where="+where.map(writeFilter).join(","),!!own && "own=1"]);

/** The two halves of the view. Your council comes first in `keys`. Moving between them keeps it, the others and the lens you were on. */
export function analysePath(keys:string[],by?:string|null,params?:Query|null) {
  const [mine,...others]=keys;
  return !mine ? COUNCILS : by && measures.has(by) ? link(COUNCILS+"/"+mine+"/"+lensOf(by).id,[beside(others),"by="+by,...carry(params)]) : link(COUNCILS+"/"+mine,[beside(others)]);
}
export const comparePath=(keys:string[],by?:string|null,params?:Query|null)=>keys.length ? link(COMPARE,[beside(keys),by && "by="+by,...carry(params)]) : COMPARE;
