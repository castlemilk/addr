import type { DatabaseSync, SQLOutputValue } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { snapshot, suburbByCode, words } from "../suburbs/database";
import { streetLabel } from "../suburbs/format";
import { searchSuburbs } from "../suburbs/search";
import { isSal, locationPath, states, stateNames, type Suburb } from "../suburbs/types";
import { australia, current, streetKey, type Children, type Location, type Place } from "./model";
import { suburbLandscape } from "./landscapes";

type State = typeof states[number];
type Row = Record<string,SQLOutputValue>;
const statePlace = (key:State):Place => ({ key, label:stateNames[key], level:"state" });
const locality = (s:Suburb):Place => ({ key:s.salCode, label:s.name, level:"suburb" });
const street = (sal:string, name:string):Place => ({ key:streetKey(sal,name), label:streetLabel(name), level:"street" });
const columns = "a.uuid,a.sal,a.number,a.street,a.unit,a.id,"+
  " EXISTS(SELECT 1 FROM address b WHERE b.sal=a.sal AND b.street=a.street"+
  " AND b.street_sort=a.street_sort AND b.number=a.number AND b.unit IS a.unit AND b.uuid<>a.uuid) AS duplicate";

function property(row:Row):Place {
  const name = [row.unit && "Unit "+row.unit, row.number, row.street].filter(Boolean).join(" ");
  const source = String(row.uuid).startsWith("vicmap-addr-") ? "Vicmap " : "Local ";
  return { key:String(row.uuid), label:streetLabel(name)+(row.duplicate ? " ("+source+row.id+")" : ""), level:"property" };
}

function missing():never {
  throw new EvidenceError(404,"We couldn’t find that location in the current register. Choose another place.");
}

// Always derive the full ancestry from the installed release. Neither a parcel
// nor a map pin identifies a unit. Only a verified register peer shares a key.
export function resolvePlace(key:string):Location {
  if (typeof key!=="string" || !key || key.length>160) missing();
  if (key==="AU") return {trail:[australia],landscape:key,evidence:"/suburbs",description:"Explore Australian suburbs"};
  const state=states.find(s=>s===key);
  if (state) return {trail:[australia,statePlace(state)],landscape:state,evidence:"/suburbs?state="+state,description:"Explore "+stateNames[state]};
  const {db}=snapshot();
  const streetCode=key.match(/^([1-8]\d{4}):(.+)$/);
  const address=!streetCode && !isSal(key) ? db.prepare("SELECT "+columns+
    " FROM address a WHERE a.uuid=? OR a.peer=?").get(key,key) : undefined;
  const sal=address ? String(address.sal) : streetCode?.[1] ?? key;
  if (!isSal(sal)) missing();
  const s=suburbByCode(db,sal);
  const region=states.find(v=>v===s.state);
  if (!region) missing();
  const trail=[australia,statePlace(region),locality(s)];
  const result:Location={trail,landscape:suburbLandscape(db,s),evidence:locationPath(s),description:"View suburb profile"};
  // A place can have an ABS code without a town centre or a residential
  // population. Use the profile only to choose an unsourced conversation.
  if (s.zone==="conservation") result.starterFocus="nature";
  else if (s.population===0 || s.zone==="rural") result.starterFocus="access";
  if (streetCode || address) {
    const name=address ? String(address.street) : streetCode![2].trim().toUpperCase();
    if (!address && !db.prepare("SELECT 1 FROM address WHERE sal=? AND street=?").get(sal,name)) missing();
    trail.push(street(sal,name));
    result.evidence+="?"+new URLSearchParams({street:name})+"#properties";
    result.description="See properties on this street";
    if (address) {
      trail.push(property(address));
      result.evidence="/reports/"+address.uuid;
      result.description="Open property report";
    }
  }
  return result;
}

function slice(db:DatabaseSync,from:string,params:string[],columns:string,order:string,limit:number,offset:number,convert:(r:Row)=>Place) {
  const total=Number(db.prepare("SELECT count(*) AS total "+from).get(...params)?.total);
  const rows=db.prepare("SELECT "+columns+" "+from+" ORDER BY "+order+" LIMIT ? OFFSET ?")
    .all(...params,limit,offset);
  return {total,results:rows.map(convert)};
}

// Children are paged independently of discussion activity. A new place can
// always be reached before anyone posts there.
export function childPlaces(place:Location, q="", offset=0, limit=6):Children {
  const {trail}=place;
  const {level,key}=current(trail);
  if (q.length>128 || !Number.isInteger(offset) || offset<0 || offset>100000) throw new EvidenceError(400,"Check the location search.");
  if (level==="country") {
    const choices=states.map(statePlace).filter(v=>words(v.label+" "+v.key).includes(words(q)));
    return {total:choices.length,results:choices.slice(offset,offset+limit)};
  }
  if (level==="property") return {results:[],total:0};
  const {db}=snapshot();
  if (level==="state") {
    const page=searchSuburbs({q,offset,limit,state:key});
    const results=page.results.map(s=>({...locality(s),landscape:suburbLandscape(db,s)}));
    return {total:page.page.total,results};
  }
  if (level==="suburb") {
    return slice(db,"FROM (SELECT street,count(*) AS n FROM address WHERE sal=? AND instr(street,?)>0 GROUP BY street)",
      [key,q.trim().toUpperCase()],"street,n","n DESC,street",limit,offset,r=>street(key,String(r.street)));
  }
  const terms=words(q).replace(/^unit /,"");
  return slice(db,"FROM address a WHERE sal=? AND street=? AND instr(' '||query,?)>0",
    [trail[2].key,key.slice(key.indexOf(":")+1)," "+terms],columns,"street_sort,uuid",limit,offset,property);
}
