import { EvidenceError } from "../explorer/evidence-error";
import { snapshot,suburbByCode } from "./database";
import type { Comparables,Valuation } from "./types";

const method="Match the same dwelling type and locality within 2 km and the preceding 365 days, with land and building areas each within 20%. Select 5–12 other sites by distance, then recency. No price adjustments. The interval is the median ±15%. Require at least 20 independently tested sales from later, separate sites, at least 80% test coverage, at most 10% median absolute percentage error and at least 80% inside the interval.";
const note="Indicative screening only. A locality median cannot establish an individual property value.";

export function valuation(uuid:string,version?:string):Valuation {
  const {db,release,manifest}=snapshot(version);
  const row=db.prepare("SELECT sal,uuid,parcel FROM address WHERE uuid=? OR peer=?").get(uuid,uuid);
  if (!row) throw new EvidenceError(404,"This property is absent from the installed suburb release.");
  const suburb=suburbByCode(db,String(row.sal));
  const evidence:Comparables={release,uuid,suburb,method,results:[],reasons:[]};
  const result:Valuation={evidence,available:false,confidence:"Unavailable",note,lowAud:null,highAud:null,validation:null};
  if (!row.parcel) evidence.reasons.push("There is no single verified parcel for this address.");
  if (!manifest.transactions) {
    evidence.reasons.push("No authorised comparable transactions are installed.","Independent sales validation is unavailable.");
    return result;
  }
  const item=db.prepare("SELECT a.evidence,v.report FROM appraisal a LEFT JOIN validation v USING(sal,kind) WHERE a.uuid=?")
    .get(String(row.uuid));
  if (!item) {
    evidence.reasons.push("Verified dwelling type, land and building measurements are required to match sales.");
    return result;
  }
  const stored=JSON.parse(String(item.evidence));
  const sale=db.prepare("SELECT summary FROM comparable WHERE id=? AND split='train' AND sal=?");
  evidence.results=stored.matches.map(({id,distanceM}:{id:string;distanceM:number})=>({
    ...JSON.parse(String(sale.get(id,suburb.salCode)?.summary)),distanceM,
  }));
  evidence.method="Subject at "+stored.asOf+" · "+stored.dwellingType+" · land "+stored.landM2+" m² · building "+stored.buildingM2+" m². "+method;
  evidence.reasons.push(...stored.reasons);
  const validation=item.report ? JSON.parse(String(item.report)) : null;
  result.validation=validation;
  if (!validation?.passed || validation.asOf!==stored.asOf || validation.tested<20 ||
      !(validation.coverage>=80 && validation.medianError!=null && validation.medianError<=10 && validation.intervalCoverage>=80)) evidence.reasons.push("Independent dated sales have not met the validation thresholds for this locality and dwelling type.");
  // The extract has a UTC calendar date, not a timestamp. Keep the whole 90th day.
  const days=Math.floor((Date.now()-Date.parse(stored.asOf))/86400000);
  if (!Number.isFinite(days) || days<0 || days>90) evidence.reasons.push("The transaction extract needs refreshing.");
  if (!evidence.reasons.length && evidence.results.length>=5 && stored.low>0 && stored.high>stored.low) {
    return {...result,available:true,lowAud:stored.low,highAud:stored.high,confidence:"Indicative"};
  }
  return result;
}
