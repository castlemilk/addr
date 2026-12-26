import type { Suburb } from "../suburbs/types";

/** Where the council view lives. Move the folder src/app/council and change this line to put it under another address. */
export const COUNCILS="/council";
/** What the side of addr that holds it is called, in its menu and page titles. */
export const SIDE="business";

export const COMPARE=COUNCILS+"/compare";
/** Up to this many councils side by side. */
export const TOGETHER=4;
export const councilPath=(c:{state:string;slug:string})=>COUNCILS+"/"+c.state.toLowerCase()+"/"+c.slug;
export const councilSlug=(name:string)=>name.normalize("NFKD").replace(/[^\x00-\x7F]/g,"").toLowerCase().replace(/['’.()]/g,"").replace(/[^a-z0-9]+/g,"-").replace(/^-|-$/g,"");
export const placePath=(s:Pick<Suburb,"state"|"slug">)=>"/suburbs/"+s.state.toLowerCase()+"/"+s.slug;
/** `vic/yarra-ranges,vic/casey`, without repeats or anything that isn't a council's address. */
export const readCouncils=(text:string|null|undefined)=>[...new Set((text ?? "").toLowerCase().split(",").filter(part=>/^[a-z]{2,3}\/[a-z0-9-]{1,60}$/.test(part)))].slice(0,TOGETHER);
