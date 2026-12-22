import { useEffect, useState } from "react";
import { ArrowLeft, ArrowUpRight, Download } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { addressParts, csv, download, format } from "@/lib/explorer/display";
import { sitesLink } from "@/lib/explorer/street";
import { EvidenceRequestError, requestEvidence, roofUrl } from "@/lib/sites/client";
import { roofStudy, studyLink, sunAssessment, type RoofModel } from "@/lib/sites/roof";
import { matchingAddress, type SiteQuery, type SiteRecordJson, type SiteResults } from "@/lib/sites/types";
import { SunSettings } from "./RoofLight";
import { SunIcon } from "./RoofPreview";
import styles from "./sites.module.css";
import ui from "./roof-light.module.css";

type Reading={address:SiteRecordJson["addresses"][number];model?:RoofModel;unavailable?:string};

/** Read the models in page order, one at a time. A failed request can be
 * retried in place. A documented evidence gap is a completed observation. */
export default function CompareSun({page,start,query,close}:{page:SiteResults;start:number;query:SiteQuery;close:()=>void}) {
  const [records,setRecords]=useState<Reading[]>([]);
  const [failed,setFailed]=useState(false);
  const study={...roofStudy(useSearchParams()),sun:true};
  const {season,min,trees}=study;
  const site=page.results[records.length];
  const address=site && matchingAddress(site,query.streetName);
  useEffect(()=>{
    if (!address || failed) return;
    const controller=new AbortController();
    const {signal}=controller;
    const uuid=(address.local??address).uuid;
    const add=(row:Reading)=>{
      if (!signal.aborted) setRecords(previous=>[...previous,row]);
    };
    // Let an immediate unmount or selection change cancel the request before
    // starting the (expensive) first model. Retrying still resumes at this site.
    queueMicrotask(async () => {
      if (signal.aborted) return;
      try {
        const model=await requestEvidence<RoofModel>(roofUrl(uuid,true),signal);
        if (model.uuid!==uuid || !model.sunlight || !model.catchment) throw Error("Incomplete roof response.");
        add({address,model,unavailable:model.sunlight.unavailable});
      } catch (error) {
        if (signal.aborted) return;
        if (error instanceof EvidenceRequestError && error.status===422) add({address,unavailable:error.message});
        else setFailed(true);
      }
    });
    return ()=>controller.abort();
  },[address,failed]);

  const rows=records.map(({address,model,unavailable},index)=>{
    const sun=sunAssessment(model,study);
    const reason=unavailable || (sun ? "" : "Incomplete sunlight data.");
    return {address,model,sun,reason,site:page.results[index],position:start+index+1};
  });
  const complete=!address;
  if (complete) rows.sort((a,b)=>(b.sun?.total??-1)-(a.sun?.total??-1));
  const measured=rows.filter(row=>row.sun).length;
  const save=()=>download(csv([
    ["site_snapshot","selection","result_number","matching_sites","site_key","site_address_pfis",
      "address_pfi","address_uuid","model_uuid","address","roof_source","profile","terrain",
      "shared_roof_recorded","date","crowns","minimum_h","sloped_m2","area_at_minimum_m2","area_lost_to_trees_m2",
      "unavailable","notes","method","warnings","radius_m","modelled_roofs","crowns_used","crowns_skipped","attribution",
      "extra_m2_if_30_min_less","lost_m2_if_30_min_more","sample_minutes"],
    ...rows.map(({site,position,address:a,model:m,sun,reason})=>[
      page.release.version,JSON.stringify(query),position,page.totals.sites,site.key,site.addresses.map(address=>address.id).join("|"),
      a.id,a.uuid,(a.local??a).uuid,a.name,
      m?.source,m?.profile,m?.terrain,m && String(m.sharedRoof),season==="summer" ? "15 January" : "15 July",
      trees ? "included" : "excluded",min,m?.measurements.surfaceM2,sun?.total,sun?.loss,reason,m?.notes,
      m?.sunlight?.note,m?.sunlight?.warnings.join(" "),m?.sunlight?.radiusM,m?.sunlight?.roofs,
      m?.sunlight?.crowns,m?.sunlight?.missingCrowns,page.release.credit,sun?.gain,sun?.drop,m?.sunlight?.sampleMinutes]),
  ]),"addr-sunlight-page-"+page.results[0].addresses[0].id+".csv","text/csv;charset=utf-8");

  return <div className={styles.rain} data-compare-sun={complete ? "complete" : "pending"}>
    <div className={ui.compareTop}>
      <button onClick={close}><ArrowLeft size={15}/>{complete ? "Site results" : "Stop comparison"}</button>
      {complete && <button onClick={save}><Download size={15}/>Comparison CSV</button>}
    </div>
    <div className={ui.study}>
      <SunSettings study={study}/>
      <strong role="status">{complete ? measured+" of "+rows.length+" sites have an estimate" :
        records.length+" of "+page.results.length+" sites checked"}</strong>
      <p>Sloped area with at least {min} h of direct sun, 8 am to 5 pm. One roof per site on this page. Shared roofs may repeat.</p>
      {failed && <div className={styles.notice} role="alert">
        Couldn’t read {addressParts(address.name).street}. The comparison is paused. <button onClick={()=>setFailed(false)}>Retry</button>
      </div>}
      <div className={ui.rows}>
        {rows.map(({address:a,model,sun,reason,site})=><a key={site.key} data-sun-site={a.id}
          href={sitesLink(a.uuid,"roof")+studyLink(study)} target="_blank" rel="noopener noreferrer">
          {model && sun && <SunIcon model={model} sunlight={sun}/>}
          <span>{addressParts(a.name).street}
            <small>{model?.sharedRoof && <b>Shared roof · </b>}{reason || model?.source}</small>
            {site.addresses.length>1 && <small>1 of {site.addresses.length} addresses checked</small>}
          </span>
          {sun && model && <strong>{format(sun.total,"m²")}<small>of {format(model.measurements.surfaceM2,"m²")}</small></strong>}
          <ArrowUpRight size={15} aria-label="Open roof in a new tab"/>
        </a>)}
      </div>
      <p>Roof profiles and tree heights are estimates. Check each site’s coverage before comparing it with another. These areas include fixtures.</p>
    </div>
  </div>;
}
