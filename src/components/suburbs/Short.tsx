"use client";

import type { ReactNode } from "react";
import Link from "next/link";
import { ArrowDown,ArrowRight,CalendarDays,House,Landmark,MapPinned,MessagesSquare,Newspaper,Scan,Search,Tag,TrainFront,Users,Waves,type LucideIcon } from "lucide-react";
import { usePosts } from "@/components/public/held";
import { briefUrl } from "@/lib/brief/model";
import { placeUrl,updatesUrl } from "@/lib/community/model";
import { publicSite } from "@/lib/public/mode";
import { councilName,count,growth,money,number,percent,period,unit,zone } from "@/lib/suburbs/format";
import type { Profile } from "@/lib/suburbs/types";
import Answers,{ type Answer } from "./Answers";
import ui from "./profile.module.css";

const sentence=(...parts:(string|false|null|undefined)[])=>{
  const said=parts.filter(Boolean).join(" and ");
  return said && said[0].toUpperCase()+said.slice(1)+".";
};
const whole=(share:number)=>share>0 && share<1 ? percent(share) : number(share)+"%";

/** The page in six lines. Each says what its part comes to, and a part with no reading keeps its line. */
export function InShort({data:{suburb:s,census:c,amenities:a,planning:p}}:{data:Profile}) {
  const share=s.zone ? p?.zoneSharesPct?.[s.zone] : undefined,land=s.zone && zone(s.zone);
  const controls=([["flood planning areas",s.floodPercent],["bushfire prone",s.bushfirePercent]] as const).filter(([,v])=>v!=null);
  const rows:Answer[]=[
    {id:"market",icon:Tag,name:"Prices",from:"Official sales, "+period(s),text:s.price!=null && money(s.price)+" is the median house."+
      (s.growth==null ? "" : s.growth===0 ? " The same as a year before." : (s.growth>0 ? " Up " : " Down ")+growth(Math.abs(s.growth)).replace("+","")+" in a year.")},
    {id:"population",icon:Users,name:"People",from:"Census 2021",text:s.population!=null && count(s.population,"person","people")+"."+(s.medianAge!=null ? " The median age is "+number(s.medianAge)+"." : "")},
    {id:"homes",icon:House,name:"Homes",from:"Census 2021",text:sentence(c.pct_separate_house!=null && whole(c.pct_separate_house)+" are separate houses",c.pct_rented!=null && whole(c.pct_rented)+" of homes are rented")},
    {id:"lifestyle",icon:TrainFront,name:"Getting to things",from:"Suburb estimate",estimate:true,text:sentence(a.nearestSupermarketKm!=null && "the nearest supermarket is "+unit(a.nearestSupermarketKm," km")+" away",
      a.nearestTrainKm!=null && "the nearest train station "+(a.nearestSupermarketKm!=null ? "" : "is ")+unit(a.nearestTrainKm," km"))},
    {id:"environment",icon:Waves,name:"Flood and fire",from:"Planning maps",text:controls.length>0 && (controls.every(([,v])=>v===0) ?
      "No "+controls.map(([name])=>name==="bushfire prone" ? "bushfire prone land" : name).join(" or ")+" mapped here. That doesn’t rule out "+(s.floodPercent!=null ? "flooding." : "fire.") :
      sentence(...controls.map(([name,v])=>(v===0 ? "none" : whole(v!))+" is "+(name==="bushfire prone" ? name : "in "+name))))},
    {id:"planning",icon:Scan,name:"Planning",from:"Planning maps",text:land && (share!=null && share>=50 ? "Mostly "+land.toLowerCase()+" land." : land+" land is the largest part"+(share!=null ? ", at "+whole(share) : "")+".")},
  ];
  return <Answers title={s.name+" in short"} note="Press one for its figures and sources." rows={rows}/>;
}

function Way({icon:Icon,href,name,children}:{icon:LucideIcon;href:string;name:string;children:ReactNode}) {
  const here=href.startsWith("#"),inside=<><Icon size={22} aria-hidden/><strong>{name}</strong><span>{children}</span>{here ? <ArrowDown size={18} aria-hidden/> : <ArrowRight size={18} aria-hidden/>}</>;
  return <li>{here ? <a href={href}>{inside}</a> : <Link href={href} prefetch={false}>{inside}</Link>}</li>;
}

/** Everywhere to go from a suburb, in one list. A way with nothing at the end of it is left out. */
export function Onward({data:{suburb:s,council,neighbours},homes,council:page}:{data:Profile;homes:number;council?:string}) {
  const posts=usePosts(s.salCode),[next]=neighbours;
  return <section className={"su-screen "+ui.onward} aria-labelledby="onward"><h2 id="onward">Go on from here</h2><ul>
    {homes>0 && <Way icon={House} href="#for-sale" name={count(homes,"home")+" for sale"}>In {s.name}</Way>}
    {page && council && <Way icon={Landmark} href={page+"?pick="+s.salCode} name={councilName(council.displayName)}>Its suburbs, side by side</Way>}
    {!publicSite && <Way icon={MessagesSquare} href={placeUrl(s.salCode)} name={posts ? count(posts,"post") : "Community"}>{posts ? "What people are talking about" : "Be the first to say something"}</Way>}
    <Way icon={Newspaper} href={updatesUrl(s.salCode)} name="What’s changing">Council notices and housing figures</Way>
    <Way icon={CalendarDays} href={briefUrl(s.salCode)} name="Local brief">The news for {s.name}, on one page</Way>
    {!publicSite && s.addresses>0 && <Way icon={Search} href="#properties" name="Find an address here">{count(s.addresses,"address","addresses")}</Way>}
    {next && <Way icon={MapPinned} href="#compare" name="Next door">{next.name}{neighbours.length>1 && " and "+number(neighbours.length-1)+" more"}</Way>}
  </ul></section>;
}
