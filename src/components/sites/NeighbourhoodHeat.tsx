import { useState } from "react";
import { ArrowRight, ArrowUpRight, MapPinned, Sun } from "lucide-react";
import Link from "next/link";
import { format, nice } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { scenarioLink, type ScenarioReport } from "@/lib/scenarios/types";
import { selectedAddress, useEvidence } from "@/lib/sites/client";
import { blockScales, blockColour, excess, heatLink, heatScopes, share, type BlockMetric } from "@/lib/sites/heat";
import type { Assessment, HeatIndex, HeatReading, SiteHeat, SiteQuery } from "@/lib/sites/types";
import styles from "./heat.module.css";
import siteStyles from "./sites.module.css";

export function HeatLegend({metric,filtered}:{metric:BlockMetric;filtered:boolean}) {
  const {steps,colours,unit}=blockScales[metric];
  return <div className={styles.legend} aria-label="Block colour key">
    <strong>{metric==="trees" ? "Block tree cover (%)" : "Above non-urban baseline (°C)"} · 2018</strong>
    <div className={styles.key}>
      {colours.map((colour,i)=><span key={colour}>
        <i style={{background:colour}} aria-hidden/>
        <span>{i===0 ? "<"+steps[0] : i===steps.length ? steps[i-1]+"+" : steps[i-1]+"–"+steps[i]}
          <span className={styles.srOnly}>{unit}</span></span>
      </span>)}
    </div>
    <span className={styles.keyNote} data-filtered={filtered}><i/>{filtered ? "Matching sites" : "No reading"}</span>
  </div>;
}

export function HeatFilters({query}:{query:SiteQuery}) {
  const [scope,setScope]=useState(query.heatScope??"");
  const gap=scope==="unmapped";
  return <fieldset className={styles.filters}>
    <legend>Neighbourhood heat · 2018</legend>
    <label>Coverage
      <select name="heatScope" value={scope} onChange={e=>setScope(e.target.value)}>
        <option value="">Any</option>
        {Object.entries(heatScopes).filter(([key])=>key!=="all").map(([key,name])=>
          <option key={key} value={key}>{name}</option>)}
        {scope==="all" && <option value="all">{heatScopes.all}</option>}
      </select>
    </label>
    {!gap && <>
      <div className={siteStyles.pair}>
        <label>Min. excess (°C)<input type="number" placeholder="Any" step="any" min="-50" max="50" name="minHeatC" defaultValue={query.minHeatC}/></label>
        <label>Block trees below (%)<input type="number" name="blockTreesBelow" min="0" max="100" step="any" placeholder="Any"
          onInput={e=>e.currentTarget.setCustomValidity(e.currentTarget.valueAsNumber===0 ? "Enter a percentage above zero." : "")} defaultValue={query.blockTreesBelow}/></label>
      </div>
      <label>Mesh block code<input name="heatBlock" defaultValue={query.heatBlock} placeholder="Any block" type="text"
        pattern="[0-9]{11}" maxLength={11} inputMode="numeric" title="Enter the 11 digits shown on the heat map."/></label>
    </>}
    <small>{gap ? "A lot may intersect a block even if its address pin has no reading." :
      "Heat and tree cover use the block at the address pin. Excess is the land surface difference from a non-urban baseline."}</small>
  </fieldset>;
}

function Source({index}:{index:HeatIndex}) {
  return <details className={styles.source}>
    <summary>Source and limitations</summary>
    <p>{index.note}</p><p>{index.timing}</p>
    <p>Victoria used Landsat surface data and 2016 ABS mesh blocks. Tree cover includes vegetation at least 3 m tall. The lot canopy estimate uses separate imagery.</p>
    <p>{index.credit}</p>
    <div><a href={index.url} target="_blank" rel="noreferrer">Victoria’s map<ArrowUpRight size={13}/></a>
      <a href={index.studyUrl} target="_blank" rel="noreferrer">Study<ArrowUpRight size={13}/></a>
      <a href={index.dictionaryUrl} target="_blank" rel="noreferrer">Fields<ArrowUpRight size={13}/></a>
      <a href={index.blockLicence} target="_blank" rel="noreferrer">Blocks · CC BY 4.0</a></div>
    <small>Local version {index.version}</small>
  </details>;
}

function BlockReading({heat}:{heat:SiteHeat}) {
  const {block,suburb}=heat;
  if (!block) return <div className={styles.empty}>
    <strong>{heat.pinStatus==="boundary" ? "The pin is on a shared boundary" : "No mapped block at this pin"}</strong>
    <p>{heat.shares.length ? "Part of the lot is mapped. Its overlaps are listed below." :
      "This address is outside the mapped urban area."} A missing reading gives no indication of local heat.</p>
    {suburb && <span>{nice(suburb.code)} suburb · {excess(suburb.excessC)}</span>}
  </div>;
  const diff=suburb && block.excessC-suburb.excessC;
  return <div className={styles.temperature}>
    <div className={styles.readings}>
      <div><span>Block at this pin</span><b>{excess(block.excessC)}</b></div>
      {suburb && <div><span>{nice(suburb.code)}</span><b>{excess(suburb.excessC)}</b></div>}
    </div>
    <div className={styles.scale} aria-hidden>
      {blockScales.heat.colours.map(c=><i key={c} style={{background:c}}/>)}
      <b style={{left:scaleAt(block.excessC)}}/>
      {suburb && <span style={{left:scaleAt(suburb.excessC)}}/>}
    </div>
    <p>{diff!=null && <strong>{Math.abs(diff)<.005 ? "Level with the suburb" :
      Math.abs(diff).toFixed(2)+"°C "+(diff>0?"above":"below")+" the suburb"}. </strong>}
      Both figures describe land surfaces relative to the study’s non-urban baseline. Air temperature at the house is unknown.</p>
  </div>;
}

// Six equal intervals, with values outside the two open-ended bins
// pinned just inside the bar. Printed figures retain their actual values.
function scaleAt(value:number) {
  const {steps}=blockScales.heat;
  return Math.max(1,Math.min(99,(value-steps[0]+1)/(steps.length+1)*100))+"%";
}

function Vegetation({block}:{block:HeatReading}) {
  const classes=[
    ["Trees",block.treePercent,"#11796b"],["Shrubs",block.shrubPercent,"#86ae65"],["Grass",block.grassPercent,"#dca33c"],
  ] as const;
  return <div className={styles.vegetation}>
    <div><strong>Block vegetation</strong><b>{share(block.vegetationPercent)}</b></div>
    <div className={styles.bar}>{classes.map(([label,value,colour])=><i key={label} style={{width:value+"%",background:colour}}/>)}</div>
    <ul>{classes.map(([label,value,colour])=><li key={label}>
      <i style={{background:colour}}/>{label} <b>{share(value)}</b></li>)}</ul>
    <details>
      <summary>Tree cover by height</summary>
      <dl>{([["3–10 m",block.smallTreePercent],["10–15 m",block.mediumTreePercent],["15 m+",block.largeTreePercent]] as const)
        .map(([label,value])=><div key={label}><dt>{label}</dt><dd>{share(value)}</dd></div>)}</dl>
    </details>
  </div>;
}

export function HeatInspector({assessment,filterBlock}:{assessment:Assessment;filterBlock:(code:string)=>void}) {
  const {site,heatIndex}=assessment;
  const {chosen}=selectedAddress(assessment);
  const preview=useEvidence<ScenarioReport>(propertyPath("heat",chosen.uuid)+"?season=summer&hour=15&trees=true");
  const shade=preview.data?.result;
  if (!site.heat || !heatIndex) return <p role="status">No verified heat layer for this address.</p>;
  const {heat}=site;
  const {block,shares,coveragePercent}=heat;
  const split=shares.length>1 || coveragePercent<100 || shares[0]?.block?.code!==block?.code;
  return <section className={styles.inspector} data-heat-site={heat.addressId}>
    <div className={styles.caption}>Surface heat · {heatIndex.year} layer</div>
    <BlockReading heat={heat}/>
    {block && <Vegetation block={block}/>}
    <div className={styles.overlap}>
      <div><strong>Lot coverage</strong><b>{share(coveragePercent)}</b></div>
      {split && <ul>{shares.map(({block:b,percent})=>b && <li key={b.code}>
        <i style={{background:blockColour(b,"heat")}}/>
        <span>{b.code}{block?.code===b.code && " · pin"}</span>
        <span>{excess(b.excessC)}</span><b>{share(percent)}</b>
      </li>)}</ul>}
      {!!shares.length && split && <small>Shares use the whole lot. Small overlaps may reflect different boundary alignments.</small>}
      {block && <button className={styles.toBlock} onClick={()=>filterBlock(block.code)}>
        <MapPinned size={15}/>Sites in block {block.code}<ArrowRight size={15}/></button>}
    </div>
    <div className={styles.lot}>
      <div><strong>On this lot</strong><span>{site.canopyPercent==null ? "Canopy unknown" : format(site.canopyPercent,"%")+" estimated canopy"}</span></div>
      {preview.pending && <p role="status">Checking the summer shade model…</p>}
      {preview.error && <p role="status">Shade preview unavailable. <button onClick={preview.retry}>Retry</button></p>}
      {preview.data?.unavailable && <p>Shade unavailable. {preview.data.unavailable}</p>}
      {shade?.scenario==="heat" && <>
        <p>At 3 pm on 15 January the model puts <strong>{format(shade.shadePercent,"%")}</strong> of open ground in shade.
          Trees add <strong>{format(shade.treeShadeM2,"m²",0)}</strong>.</p>
        <Link href={scenarioLink(chosen,"heat")+"&daylight=addedShade"}><Sun size={16}/>Explore tree shade hours<ArrowUpRight size={15}/></Link>
      </>}
    </div>
    <Source index={heatIndex}/>
  </section>;
}

export function HeatLink({assessment,compact=false}:{assessment:Assessment;compact?:boolean}) {
  const {site:{heat},heatIndex,uuid}=assessment;
  if (!heatIndex || !heat) return null;
  const {block,suburb}=heat;
  if (compact) return <Link href={heatLink(uuid)} prefetch={false} data-heat-link>
    Block heat · {heatIndex.year}{block ? " · "+excess(block.excessC) : " · View coverage"}<ArrowUpRight size={15}/>
  </Link>;
  return <section className={styles.context} data-heat-context={heat.addressId} aria-label="Neighbourhood surface heat">
    <div><strong>Neighbourhood heat · {heatIndex.year}</strong>
      <p>{block ? "Land surface difference from a non-urban baseline." : "No single block reading at this pin."} House temperature is unknown.</p>
    </div>
    <div className={styles.contextReadings}>
      {block && <span>Block<b>{excess(block.excessC)}</b></span>}
      {suburb && <span>{nice(suburb.code)}<b>{excess(suburb.excessC)}</b></span>}
      {block && <span>Block trees<b>{share(block.treePercent)}</b></span>}
    </div>
    <Link href={heatLink(uuid)} prefetch={false} className="ex-btn" data-heat-link>View heat map<ArrowUpRight size={16}/></Link>
  </section>;
}
