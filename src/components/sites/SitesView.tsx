"use client";

import { useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ChevronDown, Download, Layers3, ListFilter, Rows3, Sigma, X } from "lucide-react";
import Link from "next/link";
import { changeQuery, format } from "@/lib/explorer/display";
import { reviewLink, selectedAddress, siteFilters, useAssessment, useRoofPlan, useSiteLayers, useSites } from "@/lib/sites/client";
import { crossingColours, drainageColours, floodColours, fullPhotoColour, groundColours, landColours, sewerColours, themes, type Mark, type Theme } from "@/lib/sites/map";
import { heatQuery } from "@/lib/sites/heat";
import { HeatLegend } from "./NeighbourhoodHeat";
import { byDrainage, byHeat, clearFilters, drainageFilters, heatFilters, filters, matchingAddress, meetsHeat, type SiteQuery, type SiteResults } from "@/lib/sites/types";
import SiteInspector, { tabs, type Tab } from "./SiteInspector";
import { Ask, Starts, type Asked } from "./Ask";
import SiteMap from "./SiteMap";
import DrainageFilters from "./DrainageFilters";
import { CrossingResults } from "./ServiceCrossings";
import { Exports, FilterPanel, FilterTags, ResultList, SelectionTotals } from "./Selection";
import styles from "./sites.module.css";

const panels={filters:"Filter sites",results:"Matching sites",totals:"Area totals",export:"Export selection"};
type Panel=keyof typeof panels;
const limit=20;
const fallback="vicmap-addr-50998375";

const Swatch=({colour,mark="plain",land}:{colour:string;mark?:Mark;land?:boolean})=><i aria-hidden data-mark={mark} data-land={land} style={{backgroundColor:colour}}/>;
const Outside=()=><span><Swatch land colour={landColours.outside}/>Outside selection</span>;

function Legend({district,query,theme,clipped,apply}:{district:SiteResults;query:SiteQuery;theme:Theme;clipped:boolean;apply:(filter:string|null)=>void}) {
  if (theme==="hydro" || theme==="drainage") return <div className={styles.themeKey}>
    <strong>{theme==="hydro" ? "Nearest Vicmap feature" : query.waterLayer ? "Nearest feature" : "Catchments per site"}</strong>
    {(theme==="hydro" || query.waterLayer ? ["Touches or overlaps","Up to 30 m","Over 30 m"] : ["3 or more","2","1"]).map((label,i)=>
      <span key={label}><Swatch colour={drainageColours[i]}/>{label}</span>)}
    <Outside/>
  </div>;
  if (theme==="utilities") return <div className={styles.themeKey} data-pins>
    <strong>After {district.utilityIndex?.insetM} m inset</strong>
    <span><Swatch colour={crossingColours.retained} mark="slash"/>Retained</span>
    <span><Swatch colour={crossingColours.below} mark="cross"/>Below {district.utilityIndex?.minLineM} m</span>
    <span><Swatch colour={crossingColours.unavailable} mark="plain"/>Unavailable</span>
    <Outside/>
  </div>;
  if (theme==="sewer") return <div className={styles.themeKey} data-pins>
    <strong>{query.sewerReview==="incomplete" ? "Incomplete checks" : "Flagged records"}</strong>
    <span><Swatch colour={sewerColours.inside} mark="slash"/>Inside</span>
    <span><Swatch colour={sewerColours.boundary} mark="cross"/>At edge</span>
    <span><Swatch colour={sewerColours.nearby} mark="plain"/>Nearby only</span>
    <Outside/>
  </div>;
  if (theme==="control" && clipped) return <div className={styles.themeKey}>
    <span><Swatch colour={themes.control.colours[4]}/>{query.planningCode} mapped area</span>
    <span><Swatch colour={landColours.rest}/>Rest of site</span>
    <Outside/>
  </div>;
  const t=district.totals;
  const attribute=theme==="coverage" ? "ground" : "flood";
  const choices=(theme==="coverage" ? [
    [null,"All sites",t.sites,"#1c1a45","plain"],["buffered","Buffered",t.bufferedGrids,groundColours.buffered,"plain"],
    ["lotOnly","Lot only",t.lotGrids-t.bufferedGrids,groundColours.lotOnly,"plain"],
    ["slopeOnly","Slope only",t.graded-t.lotGrids,groundColours.slopeOnly,"plain"],
    ["missing","No data",t.sites-t.graded,groundColours.missing,"missing"],
  ] as const : [
    [null,"All sites",t.sites,"#1c1a45","plain"],["neither","Neither",t.compared-t.studyHits-t.planningHits+t.both,floodColours.neither,"plain"],
    ["planningOnly","Planning only",t.planningHits-t.both,floodColours.planningOnly,"slash"],
    ["studyOnly","Study only",t.studyHits-t.both,floodColours.studyOnly,"back"],["both","Both",t.both,floodColours.both,"cross"],
  ] as const);
  const {colours,max,unit}=themes[theme];
  if (theme==="photos") return <div className={styles.themeKey}>
    <strong>Photo overlap</strong><span>0%</span>
    <div>{colours.map(c=><i key={c} style={{background:c}}/>)}</div><span>&lt;100%</span>
    <span><Swatch colour={fullPhotoColour}/>Full lot</span>
    <Outside/>
  </div>;
  return theme==="flood" || theme==="coverage" ?
    <div className={styles.legend} role="group" aria-label={theme==="coverage" ? "District terrain counts" : "District flood counts"}>{choices.map(([key,label,n,colour,mark])=>
      <button key={label} aria-pressed={(query[attribute]??null)===key} onClick={()=>apply(key===query[attribute] ? null : key)}>
        <Swatch colour={colour} mark={mark}/><span>{label}<b>{format(n)}</b></span>
      </button>)}</div> :
    <div className={styles.themeKey}>{theme==="trees" ? <>
      <span><Swatch colour={colours[1]} mark="slash"/>Zero detected canopy and 5+ survey trees</span>
      <button onClick={()=>changeQuery({review:query.review==="trees" ? null : "trees"})}>Toggle matches</button>
    </> : <><strong>{theme==="control" ? query.planningCode+" coverage" : themes[theme].label}</strong><span>0{unit}</span>
      <div>{colours.map(c=><i key={c} style={{background:c}}/>)}</div><span>{max}{unit}{max<100 ? "+" : ""}</span>
      {theme==="control" ? <Outside/> :
        <span><Swatch colour={landColours.unknown} mark="missing"/>Unknown</span>}</>}</div>;
}

function Empty({reset}:{reset:()=>void}) {
  return <div className={styles.blank}><Rows3 size={30}/><h2>No matching sites</h2>
    <p>Expand the selection area or remove a filter. Sites without the required measurement are excluded.</p>
    <button type="button" className="ex-btn" onClick={reset}>Clear selection</button>
  </div>;
}

function tabFor(theme:Theme):Tab {
  if (theme==="heat") return "heat";
  if (theme==="strip" || theme==="trees" || theme==="canopy") return "street";
  return theme==="grade" || theme==="coverage" ? "terrain" : theme==="footprint" ? "roof" : "flood";
}

function DistrictView({data}:{data:SiteResults}) {
  const params=useSearchParams();
  const panelKey=params.get("panel")??"";
  const panel=Object.hasOwn(panels,panelKey) ? panelKey as Panel : undefined;
  const setPanel=(name?:Panel)=>changeQuery({panel:name??null},true);
  const [asked,setAsked]=useState<Asked>();
  const study=!!data.release.study;
  const themeParam=params.get("theme")??"";
  const wantsHeat=byHeat(params);
  const heatMetric=params.get("heatMetric")==="trees" ? "trees" : "heat";
  const byCode=!!params.get("planningCode");
  const byLine=!!params.get("utilityLayer") && !!data.utilityIndex;
  const byHydro=!!data.hydroIndex && !!params.get("hydroLayer");
  const byWater=!!data.drainageIndex && byDrainage(params);
  const bySewer=!!params.get("sewerReview");
  const byPhoto=!!(params.get("minPhotoPercent") || params.get("photoReview"));
  const supplied=Object.hasOwn(themes,themeParam) && (themeParam!=="control" || byCode) &&
    (themeParam!=="hydro" || byHydro) && (themeParam!=="drainage" || byWater) && (themeParam!=="utilities" || byLine) && (themeParam!=="sewer" || (bySewer && data.sewerReviewAvailable)) && (themeParam!=="photos" || byPhoto) && (study || !["flood","study"].includes(themeParam))
    ? themeParam as Theme : undefined;
  const defaults:Record<Tab,Theme>={heat:"heat",flood:study ? "flood" : "planning",terrain:"grade",street:"strip",roof:"footprint"};
  const detail=params.get("detail")??"";
  const tab:Tab=supplied==="heat" ? "heat" : Object.hasOwn(tabs,detail) ? detail as Tab : supplied ? tabFor(supplied) : wantsHeat ? "heat" : "flood";
  const theme=tab==="heat" ? "heat" : supplied??(byHydro ? "hydro" : byWater ? "drainage" : byLine ? "utilities" : bySewer && data.sewerReviewAvailable ? "sewer" : byPhoto ? "photos" : byCode && tab==="flood" ? "control" : defaults[tab]);
  const clipped=params.has("clips") ? params.get("clips")==="1" : tab==="roof" || tab==="street" || params.get("focus")==="site";
  const switchTab=(detail:Tab)=>({detail,theme:tabFor(theme)===detail ? theme : defaults[detail]});
  const visible=useMemo(()=>siteFilters(params,filters),[params]);
  const query=useMemo<SiteQuery>(()=>{
    const values={...visible};
    if (theme==="heat" && !wantsHeat) values.heatScope="all";
    if (byHeat(values) && data.heatIndex) values.heatVersion=data.heatIndex.version;
    if ((values.planningCode || values.zoneCode || values.heritage) && data.planning) values.planningVersion=data.planning.version;
    if (values.hydroLayer && data.hydroIndex) values.hydroVersion=data.hydroIndex.version;
    if (byDrainage(values) && data.drainageIndex) values.drainageVersion=data.drainageIndex.version;
    if (values.utilityLayer && data.utilityIndex) values.utilityDigest=data.utilityIndex.sha256;
    return values;
  },[visible,theme,wantsHeat,data.heatIndex,data.planning,data.utilityIndex,data.hydroIndex,data.drainageIndex]);
  const active=Object.keys(visible).some(k=>k!=="heatScope" || visible.heatScope!=="all");
  const requested=active || byHeat(query);
  const snapshot=data.release.version;
  const filtered=useSites(requested ? {...query,limit,snapshot,overview:query.planningCode ? "control" : "ids"} : undefined);
  const current=requested ? filtered.data : data;
  const totals=current?.totals;
  const count=totals && format(totals.sites)+(totals.sites===1 ? " site · " : " sites · ")+
    format(totals.addresses)+(totals.addresses===1 ? " address" : " addresses");
  const first=current?.results[0] && matchingAddress(current.results[0],query.streetName);
  const selected=params.get("site") || (active ? first?.uuid : theme==="heat" ? "vicmap-addr-50999467" : fallback);
  const inspection=useAssessment((theme==="heat" || theme==="hydro" || theme==="drainage" || theme==="photos" || theme==="sewer" || theme==="utilities") && panel && !params.get("site") ? undefined : selected,snapshot,theme==="heat" ? data.heatIndex?.version : undefined);
  const empty=totals?.sites===0 && !params.has("site");
  const displayed=panel || empty ? undefined : inspection.data;
  const roof=useRoofPlan(tab==="roof" && displayed ? selectedAddress(displayed).chosen.uuid : undefined);
  const layers=useSiteLayers(displayed,tab);
  const addressId=selected?.match(/^(?:vicmap-addr-)?(\d+)$/)?.[1] ??
    (selected===params.get("addressUuid") ? params.get("address") : null);
  const property=addressId && selected ? "/explore?"+new URLSearchParams({address:addressId,
    ...(!/^\d+$/.test(selected) && {addressUuid:selected})}) : undefined;
  const id=inspection.data?.site.addresses[0]?.id;
  const pick=(site:string,detail?:Tab,zoom=true)=>{
    changeQuery({panel:null,site,focus:zoom?"site":null,...(detail && switchTab(detail)),address:null,addressUuid:null});
  };
  const apply=(values:Record<string,string|null>,results=false)=>{
    const newHeat=heatFilters.some(k=>values[k]!=null && values[k]!==String(query[k]));
    const newCode=values.planningCode && values.planningCode!==query.planningCode;
    const newLayer=values.utilityLayer && values.utilityLayer!==query.utilityLayer;
    const hydroChanged=!!values.hydroLayer && values.hydroLayer!==query.hydroLayer ||
      (values.maxHydroDistanceM!=null && Number(values.maxHydroDistanceM)!==query.maxHydroDistanceM);
    const waterChanged=drainageFilters.some(k=>values[k]!=null && values[k]!==query[k]) ||
      (values.maxWaterDistanceM!=null && Number(values.maxWaterDistanceM)!==query.maxWaterDistanceM);
    const keepWater=drainageFilters.some(k=>values[k]===undefined ? query[k] : values[k]);
    const newSewer=values.sewerReview && values.sewerReview!==query.sewerReview;
    const newPhotos=(values.minPhotoPercent!=null && Number(values.minPhotoPercent)!==query.minPhotoPercent) ||
      (values.photoReview!=null && values.photoReview!==query.photoReview);
    setAsked(undefined);
    const showResults=results || newHeat || newCode || newPhotos || newSewer || newLayer || waterChanged || hydroChanged ||
      (theme==="drainage" && keepWater && panel==="results");
    changeQuery({...values,panel:showResults ? "results" : null,site:null,focus:null,address:null,addressUuid:null,
      ...(values.planningCode===null && {minControlPercent:null,...(theme==="control" && {theme:null})}),
      ...((values.minPhotoPercent===null || values.photoReview===null) && theme==="photos" && {theme:null}),
      ...(values.sewerReview===null && theme==="sewer" && {theme:null}),
      ...(values.hydroLayer===null && {maxHydroDistanceM:null,...(theme==="hydro" && {theme:null})}),
      ...(values.waterLayer===null && {maxWaterDistanceM:null}),
      ...(!keepWater && theme==="drainage" && {theme:null}),
      ...(values.utilityLayer===null && {utilityInset:null,...(theme==="utilities" && {theme:null})}),
      ...(newCode && {theme:"control",detail:"flood"}),
      ...(newSewer && {theme:"sewer",detail:null}),
      ...(newPhotos && {theme:"photos",detail:null}),
      ...(newLayer && {theme:"utilities",detail:null}),
      ...(waterChanged && keepWater && {theme:"drainage",detail:null}),
      ...(hydroChanged && {theme:"hydro",detail:null}),
      ...(newHeat && {theme:"heat",detail:"heat"})});
  };
  const setTheme=(value:Theme)=>{
    if (value==="hydro") {
      apply({theme:value,detail:null,...(!byHydro && {hydroLayer:"waterbodies",maxHydroDistanceM:"150"})},true);
      return;
    }
    if (value==="drainage") {
      apply({theme:value,detail:null,...(!byWater && {catchmentSplit:"multiple"})},true);
      return;
    }
    if (value==="utilities" && data.utilityIndex?.options.length) {
      apply({theme:value,detail:null,utilityLayer:query.utilityLayer??data.utilityIndex.options[0].layer},true);
      return;
    }
    if (value==="sewer") {
      apply({theme:value,detail:null,sewerReview:query.sewerReview??"flagged"},true);
      return;
    }
    if (value==="photos") {
      apply({theme:value,detail:null,minPhotoPercent:String(query.minPhotoPercent??0)},true);
      return;
    }
    changeQuery({theme:value,detail:tabFor(value)});
  };
  const reset=()=>apply(clearFilters);
  const filterBlock=(code:string)=>apply({heatBlock:code,heatScope:null,minHeatC:null,blockTreesBelow:null,theme:"heat",detail:"heat"},true);
  const toggle=(next:Panel)=>{
    setPanel(panel===next?undefined:next);
    if (panel!==next && window.matchMedia("(max-width:920px)").matches) {
      requestAnimationFrame(()=>document.getElementById("selected-site")?.scrollIntoView({block:"start"}));
    }
  };
  const ask=(text:string)=>{
    setAsked(last=>({text,turn:(last?.turn??0)+1}));
    if (panel!=="filters") toggle("filters");
  };
  const selection=JSON.stringify(query);
  if ((theme==="heat" || wantsHeat) && !data.heatIndex) return <section className={styles.start} role="alert">
    <h1>Neighbourhood heat unavailable</h1>
    <p>This district has no verified heat layer. You can still inspect the lot and its tree cover.</p>
    <button className="ex-btn" onClick={()=>changeQuery({theme:"canopy",detail:"street",heatMetric:null,
      heatScope:null,minHeatC:null,blockTreesBelow:null,heatBlock:null,panel:null})}>View lot canopy</button>
  </section>;
  return <section className={styles.workspace} aria-label="District site analysis">
    <div className={styles.left}>
      <div className={styles.toolbar}>
        <div><h1>{data.release.district}</h1>
          <p aria-live="polite">{count ?? (
            filtered.error ? "Selection unavailable" : "Checking sites…")}</p></div>
        <Ask ask={ask}/>
        <div className={styles.actions}>
          <label className={styles.selectTheme}><Layers3 size={17} aria-hidden/>
            <select aria-label="Map layer" value={theme} onChange={e=>setTheme(e.target.value as Theme)}>
              {Object.entries(themes).filter(([k])=>(k!=="heat" || data.heatIndex) && (k!=="hydro" || data.hydroIndex) && (k!=="drainage" || data.drainageIndex) && (k!=="utilities" || data.utilityIndex?.options.length) && (k!=="sewer" || data.sewerReviewAvailable) && (k!=="control" || byCode) && (study || !["flood","study"].includes(k)))
                .map(([key,v])=><option key={key} value={key}>{key==="control" ? query.planningCode+" coverage" : v.label}</option>)}
            </select><ChevronDown size={15} aria-hidden/>
          </label>
          <button aria-expanded={panel==="filters"} onClick={()=>toggle("filters")}><ListFilter size={16}/>Filters</button>
          <button className={styles.primary} aria-expanded={panel==="export"} disabled={!totals?.sites}
            onClick={()=>toggle("export")}><Download size={16}/>Export</button>
        </div>
      </div>
      <Starts data={data} query={visible} apply={apply}/>
      <FilterTags hydroIndex={data.hydroIndex} drainageIndex={data.drainageIndex} utilityIndex={data.utilityIndex} query={visible} remove={name=>name==="all" ? reset() : apply({[name]:null})}/>
      <SiteMap data={data} heatMetric={heatMetric} filterBlock={filterBlock} filtering={active && (theme!=="heat" || !!totals?.sites)} selection={current} selected={id} pick={n=>pick("vicmap-addr-"+n,undefined,false)}
        focus={params.get("focus")==="site"} theme={theme} query={query}
        changeArea={(bbox,polygon)=>apply({bbox,polygon})} clipped={clipped} roof={roof} detail={layers}
        toggleClips={on=>changeQuery({clips:on ? "1" : "0"},true)}/>
      <footer className={styles.bottom}>
        {theme==="heat" ? <HeatLegend metric={heatMetric} filtered={active && !!totals?.sites}/> : <Legend district={data} theme={theme} clipped={clipped} query={query} apply={value=>apply({[theme==="coverage" ? "ground" : "flood"]:value})}/>}
        <div className={styles.under}>
          <span>{theme==="heat" ? "Select a lot or tap a block between sites" : theme==="hydro" ? "Vicmap Hydro · Distances from the whole site" : theme==="drainage" ? "Whole sites · Drainage mapping does not establish flood risk" :
            theme==="sewer" || theme==="utilities" ? "Dots mark addresses. Colour describes the whole site." :
            theme==="photos" ? (query.photoReview && totals?.sites ?
            (totals.sites===1 ? "Select a review point to compare photos" : "Select a number to zoom in or a point to compare photos") :
            "Colour shows how much of each lot appears on both dates") :
            theme==="control" ? (clipped ? "Mapped area inside each site" : "Colour shows whole-site coverage") :
            tab==="terrain" && layers.show("grid") && layers.terrain.data ? "Zoom in and tap the selected grid to read metres AHD" :
            theme==="coverage" ? "Buffered includes surrounding terrain" : theme==="flood" ? "District totals · select a group to filter" :
            theme==="footprint" && roof.visible && roof.sunlight ? "Roof colour shows mean direct sun. Select a facet for both dates." :
            theme==="footprint" && roof.visible && roof.data?.catchment && !roof.study.sun ? "Select a roof facet on the highlighted site" :
            theme==="strip" && clipped ? "Paths in cream · crossings in brown" : "Select a site to inspect it"}</span>
          {theme==="heat" && <button onClick={()=>apply({...clearFilters,...heatQuery,theme:"heat",detail:"heat"},true)}>Warm blocks · low canopy</button>}
          {study && theme!=="heat" && theme!=="hydro" && theme!=="drainage" && theme!=="control" && theme!=="photos" && theme!=="sewer" && theme!=="utilities" && <button onClick={()=>apply({flood:query.flood==="different"?null:"different",theme:"flood",detail:"flood"})}
            aria-pressed={query.flood==="different"}>{query.flood==="different" ? "Clear difference filter" : "Show differences"}</button>}
          <button onClick={()=>toggle("results")} aria-expanded={panel==="results"} disabled={!totals?.sites}><Rows3 size={15}/>Results</button>
          <button onClick={()=>toggle("totals")} aria-expanded={panel==="totals"} disabled={!totals?.sites}><Sigma size={15}/>Area totals</button>
        </div>
      </footer>
    </div>
    <aside id="selected-site" className={styles.side} aria-label="Site and selection details" key={panel??selected??"default"}>
      {panel ? <div className={styles.panel}>
        <div className={styles.intro}><div><h2>{panels[panel]}</h2>
          <p>{count ?? (filtered.error ? "Selection unavailable" : "Checking selection…")}</p></div>
          <button className={styles.close} onClick={()=>setPanel(undefined)} aria-label="Close panel"><X size={20}/></button>
        </div>
        {panel==="results" && byHydro && data.hydroIndex &&
          <DrainageFilters hydro index={data.hydroIndex} query={query} choose={(key,value)=>apply({[key]:value},true)}/>}
        {panel==="results" && byWater && data.drainageIndex &&
          <DrainageFilters index={data.drainageIndex} query={query} choose={(key,value)=>apply({[key]:value},true)}/>}
        {panel==="results" && query.utilityLayer && data.utilityIndex && <CrossingResults index={data.utilityIndex} query={query}/>}
        {panel==="filters" ? <FilterPanel hydroIndex={data.hydroIndex} heatAvailable={!!data.heatIndex} drainageIndex={data.drainageIndex} utilityIndex={data.utilityIndex} key={selection+(asked?.turn??"")} asked={asked?.text} query={visible} study={study} sewerAvailable={data.sewerReviewAvailable} planning={data.planning} streetNames={data.streetNames} apply={apply}/> :
          filtered.error ? <div role="alert"><p>{filtered.error}</p><div className={styles.inlineLinks}>
            <button onClick={filtered.retry}>Retry</button><button onClick={reset}>Reset to district</button></div></div> :
          current && current.totals.sites>0 ? <>
            {panel==="totals" && <SelectionTotals totals={current.totals}/>}
            {panel==="results" && <ResultList key={selection} query={query} first={current} pick={pick}/>}
            {panel==="export" && <Exports key={selection} data={current} query={query}/>}
          </> : filtered.pending ? <p role="status">{query.photoReview ? "Checking both photo dates against current outlines…" :
            byHydro ? "Checking nearby Vicmap Hydro records…" : byWater ? "Checking whole-site catchments and nearby water features…" :
            query.sewerReview ? "Checking sewer records against source fields and terrain…" : "Loading…"}</p> : <Empty reset={reset}/>}
        <button className={styles.back} onClick={()=>setPanel(undefined)}><ArrowLeft size={16}/>Site details</button>
      </div> : filtered.error || inspection.error ? <div className={styles.blank} role="alert"><h2>Site data unavailable</h2>
        <p>{filtered.error || inspection.error}</p>
        <button className="ex-btn" onClick={filtered.error ? filtered.retry : inspection.retry}>Retry</button>
        <button onClick={reset}>Reset to district</button>
        {property && <Link href={property}>Open property</Link>}
      </div> : empty ? <Empty reset={reset}/> :
        inspection.data ? <SiteInspector filterBlock={filterBlock} drainageAvailable={!!data.drainageIndex} assessment={inspection.data} roof={roof} layers={layers} tab={tab} setTab={detail=>changeQuery({...switchTab(detail),...(detail==="heat" && {focus:"site",site:selected??null})},true)}
          pick={pick} code={query.planningCode} percent={id && current?.controlPercent[id]} photoPercent={id && current?.photoPercent[id]}
          hydro={id ? current?.hydroMatches?.[id] : undefined} hydroAvailable={!!data.hydroIndex}
          drainage={id ? current?.drainageMatches?.[id] : undefined}
          crossing={id ? current?.utilityMatches?.[id] : undefined} lineLabel={data.utilityIndex?.options.find(s=>s.layer===query.utilityLayer)?.label}
          query={query} sewer={id ? current?.sewerMatches?.[id] : undefined} review={id ? reviewLink(id,current?.photoReviews?.[id],query) : undefined}
          outside={!!(active && id && current && (!current.matchedIds.includes(id) ||
            (wantsHeat && inspection.data.site.heat && !meetsHeat(inspection.data.site.heat,query))))}/> :
          <div className={styles.blank} role="status">Loading site evidence…</div>}
    </aside>
  </section>;
}

export default function SitesView() {
  const map=useSites({overview:"map",limit});
  return map.data ? <DistrictView data={map.data}/> : <section className={styles.start}>
    {map.error ? <div role="alert"><h1>District map unavailable</h1><p>{map.error}</p>
      <button className="ex-btn" onClick={map.retry}>Try again</button> <Link href="/explore">Back to Explorer</Link></div> :
      <div role="status"><Layers3 size={30}/><h1>Opening the district…</h1><p>Loading site outlines and roads</p></div>}
  </section>;
}
