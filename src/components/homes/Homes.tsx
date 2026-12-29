"use client";

import { useCallback,useEffect,useRef,useState } from "react";
import Link from "next/link";
import { ArrowRight,SlidersHorizontal } from "lucide-react";
import { homePath,useHomes } from "@/lib/homes/client";
import { sunHours,type Home,type HomeDetail,type HomeList,type Season } from "@/lib/homes/types";
import { clock,lightAt,sunOn } from "@/lib/sun";
import { count,number } from "@/lib/suburbs/format";
import { Failure,Loading,Shell,useQuery } from "../suburbs/Common";
import HourSky from "../views/HourSky";
import Pick from "../views/Pick";
import Track from "../views/Track";
import views from "../views/views.module.css";
import { Credit,HourBars,openText,Rooms,Shot } from "./Parts";
import styles from "./homes.module.css";

type Light=Pick<HomeDetail,"sun"|"sunIssue">;
export type Order="sun"|"price"|"land";
export type Wants={steepest:number;large:boolean;dry:boolean};
const STEEP=30,HOUR=15,melbourne={lat:-37.8,lon:145};
const days={summer:"15 January",winter:"15 July"};
const sunAt=(season:Season,hour:number)=>season==="summer" ? sunOn(melbourne,11,15,hour) : sunOn(melbourne,10,196,hour);

type Choices={hour:number;season:Season;order:Order;wants:Wants};
/** What an address asks for. Anything it leaves out or gets wrong is as the page first opens. */
export function asked(params:Pick<URLSearchParams,"get">):Choices {
  const hour=Number(params.get("hour")),slope=params.get("slope"),steepest=Number(slope),order=params.get("order");
  return {hour:sunHours.includes(hour) ? hour : HOUR,season:params.get("season")==="summer" ? "summer" : "winter",order:order==="price" || order==="land" ? order : "sun",
    wants:{steepest:slope && Number.isInteger(steepest) && steepest>=0 && steepest<STEEP ? steepest : STEEP,large:params.get("large")==="1",dry:params.get("dry")==="1"}};
}
/** The same choices for the address, with whatever the page opens with left out. */
export const inAddress=({hour,season,order,wants:{steepest,large,dry}}:Choices)=>({hour:hour===HOUR ? null : hour,season:season==="winter" ? null : season,order:order==="sun" ? null : order,
  slope:steepest===STEEP ? null : steepest,large:large ? 1 : null,dry:dry ? 1 : null});

/** Keeps the choices in the address, so Back and a shared link open the same list. A drag settles first, because a browser
 *  limits how often an address can change. `settle` writes at once, before a link is followed. */
function useChoices() {
  const {params,change}=useQuery(),[first]=useState(()=>asked(params));
  const [hour,setHour]=useState(first.hour),[season,setSeason]=useState(first.season),[order,setOrder]=useState(first.order),[wants,setWants]=useState(first.wants);
  const late=useRef<()=>void>(undefined);
  const settle=useCallback(()=>{late.current?.();late.current=undefined;},[]);
  useEffect(()=>{
    late.current=()=>change(inAddress({hour,season,order,wants}));
    const timer=setTimeout(settle,250);
    return ()=>clearTimeout(timer);
  },[hour,season,order,wants,change,settle]);
  return {hour,setHour,season,setSeason,order,setOrder,wants,setWants,settle};
}

/** Keep the homes that fit. A home with no reading can't be shown to fit, so it's counted apart.
 * Land that a whole block of units shares isn't a reading of one unit's land. */
export function fitting(homes:Home[],{steepest,large,dry}:Wants) {
  const fits:Home[]=[];
  let unread=0;
  for (const home of homes) {
    const r=home.reading,tests=[steepest<STEEP && (r?.slope==null ? null : r.slope<=steepest),large && (r?.lotM2==null || r.sharedBy ? null : r.lotM2>=1000),
      dry && (r?.floodPercent==null ? null : r.floodPercent===0)];
    if (tests.some((t,i)=>t===false && [steepest<STEEP,large,dry][i])) continue;
    if (tests.includes(null)) unread++; else fits.push(home);
  }
  return {fits,unread};
}
/** Highest sun first, lowest price first or most land first. Anything unknown goes last and keeps its place. */
export function ordered(homes:Home[],order:Order,sun:(home:Home)=>number|undefined) {
  const value=(h:Home)=>order==="sun" ? negative(sun(h)) : order==="price" ? h.low??h.high : negative(h.reading?.sharedBy ? null : h.reading?.lotM2);
  return homes.map((home,i)=>({home,i,v:value(home)??Infinity})).sort((a,b)=>a.v===b.v ? a.i-b.i : a.v-b.v).map(x=>x.home);
}
const negative=(v:number|null|undefined)=>v==null ? undefined : -v;

// Each home's sun is worked out on the server, three at a time.
function useLight(homes:Home[]) {
  const [light,setLight]=useState<Record<string,Light>>({});
  useEffect(()=>{
    const stop=new AbortController(),queue=[...homes];
    async function work() {
      for (let home=queue.shift();home;home=queue.shift()) {
        const {id}=home;
        const got:Light=await fetch("/api/homes/"+id,{signal:stop.signal}).then(r=>r.ok ? r.json() : Promise.reject()).catch(()=>({sunIssue:"The sun couldn’t be read just now."}));
        if (stop.signal.aborted) return;
        setLight(old=>({...old,[id]:got}));
      }
    }
    for (let i=0;i<3;i++) void work();
    return ()=>stop.abort();
  },[homes]);
  return light;
}

function Row({home,light,hour,season,choose}:{home:Home;light?:Light;hour:number;season:Season;choose:(hour:number)=>void}) {
  const values=light?.sun?.[season],r=home.reading;
  return <article className={styles.row}>
    <Link href={homePath(home.id)} prefetch={false} className={styles.photo} tabIndex={-1} aria-hidden><Shot photo={home.photos[0]} sizes="(max-width:760px) 92vw, 480px"/></Link>
    <div><div className={styles.price}><strong>{home.price}</strong><Rooms home={home}/></div>
      <h2><Link href={homePath(home.id)} prefetch={false}>{home.street}, {home.suburb}</Link></h2>
      <p>{home.kind}{home.status==="under-offer" && ", under offer"}</p>
      {values ? <><HourBars label={"Sun at "+home.street+" by hour"} values={values} hour={hour} choose={choose}/>
        <p><strong>{values[sunHours.indexOf(hour)]}% of the open ground is in sun</strong> at {clock(hour)} on {days[season]}.</p></> :
        <p className="su-note" role={light ? undefined : "status"}>{light ? "No sun reading. "+light.sunIssue : "Working out the sun…"}</p>}
      <p>{[r?.lotM2!=null && number(r.lotM2)+" m² of land"+(r.sharedBy ? " shared by "+number(r.sharedBy)+" addresses" : ""),r?.slope!=null && number(r.slope,1)+"% slope",home.opens[0] && "open "+openText(home.opens[0])].filter(Boolean).join(", ").replace(/^./,c=>c.toUpperCase())}</p>
    </div></article>;
}

export function Listings({data}:{data:HomeList}) {
  const {homes,source}=data,light=useLight(homes);
  const {hour,setHour,season,setSeason,order,setOrder,wants,setWants,settle}=useChoices();
  const at=sunHours.indexOf(hour),{fits,unread}=fitting(homes,wants);
  const rows=ordered(fits,order,h=>light[h.id]?.sun?.[season][at]),waiting=homes.filter(h=>!light[h.id]).length;
  const [open,setOpen]=useState(false),narrowed=[wants.steepest<STEEP,wants.large,wants.dry].filter(Boolean).length;
  const clear=()=>setWants({steepest:STEEP,large:false,dry:false});
  return <>
    <header className={views.title}><h1>Homes with sun at {clock(hour)}</h1>
      <p>Move the sun to the hour you’d be home. The list follows it.</p></header>
    <Track label="Hour of the day" at={at} choose={i=>setHour(sunHours[i])} play={900} every={3} stops={sunHours.map(h=>{
      const {altitude}=sunAt(season,h);
      return {label:clock(h),name:clock(h),say:altitude>0 ? "The sun is "+Math.round(altitude)+" degrees high in Melbourne" : "The sun is down in Melbourne",picture:<HourSky light={lightAt(altitude,h<12)} altitude={altitude}/>};})}/>
    <div className={styles.split} onClickCapture={settle}>
      <form className={styles.filters} data-open={open} onSubmit={event=>event.preventDefault()} aria-label="Narrow it down">
        <h2>Narrow it down</h2>
        <button type="button" className={styles.narrow} aria-expanded={open} onClick={()=>setOpen(!open)}><SlidersHorizontal size={18} aria-hidden/>Narrow it down{narrowed>0 && ", "+narrowed+" on"}</button>
        <Pick label="Time of year" value={season} choose={setSeason} options={[["summer","Summer"],["winter","Winter"]]}/>
        <label>Steepest slope <output>{wants.steepest===STEEP ? "Any" : "Up to "+wants.steepest+"%"}</output>
          <input type="range" min={0} max={STEEP} value={wants.steepest} onChange={event=>setWants({...wants,steepest:Number(event.target.value)})}/></label>
        <label className={styles.tick}><input type="checkbox" checked={wants.large} onChange={event=>setWants({...wants,large:event.target.checked})}/>Land over 1,000 m²</label>
        <label className={styles.tick}><input type="checkbox" checked={wants.dry} onChange={event=>setWants({...wants,dry:event.target.checked})}/><span>Not under a flood control<small>Leaves out homes where one is mapped. It can’t show a home won’t flood.</small></span></label>
        <div className={styles.order}><p>Order by</p><Pick label="Order by" value={order} choose={setOrder} options={[["sun","Sun now"],["price","Price"],["land","Land"]]}/></div>
      </form>
      <div>
        <p role="status" className={styles.count}>{count(rows.length,"home")}{rows.length<homes.length && " of "+number(homes.length)}{unread>0 && ". Another "+number(unread)+" left out, because addr has no reading to check"}
          {waiting>0 && order==="sun" && ". The order settles once "+(waiting===1 ? "the last sun reading is" : number(waiting)+" more sun readings are")+" in"}.</p>
        {rows.map(home=><Row key={home.id} home={home} light={light[home.id]} hour={hour} season={season} choose={setHour}/>)}
        {!rows.length && <div className={styles.none}><h2>No homes match all of that</h2><p>Allow a steeper slope or a smaller block, and more may show.</p>
          <button type="button" className="su-button" onClick={clear}>Clear the filters</button></div>}
        {source && <Credit source={source}/>}
      </div>
    </div></>;
}

/** Said plainly, because a page with made-up homes would look just like a real one. */
export function NoHomes({reason}:{reason?:string}) {
  return <div className={styles.empty}><h1>No homes for sale on addr yet</h1>
    <p>addr only shows homes from a source that says it may. {reason}</p>
    <p>Until then, look up any address and see its sun, ground and street.</p>
    <Link href="/?open=report#search" className="su-button su-primary" prefetch={false}>Find an address <ArrowRight size={17} aria-hidden/></Link></div>;
}

export default function Homes() {
  const {data,error,pending,retry}=useHomes();
  return <Shell active="Homes"><main className="su-width">
    {pending && <Loading text="Opening homes for sale…"/>}{error && <Failure message={error} retry={retry}/>}
    {data && (data.homes.length ? <Listings data={data}/> : <NoHomes reason={data.reason}/>)}
  </main></Shell>;
}
