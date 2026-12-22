import { format } from "@/lib/explorer/display";
import { positive, type Assessment } from "@/lib/sites/types";
import styles from "./sites.module.css";

export function metres(value?:number|null) {
  return value==null ? "Unknown" : value>0 && value<.05 ? "<0.05 m²" : format(value,"m²");
}

export function conclusion({site:s}:Assessment) {
  const planned=positive(s.planningM2),studied=positive(s.studyM2);
  if (!planned && !studied) return s.studyM2==null ? s.planningM2==null ? "No mapped evidence available" : "No planning overlap found"
    : s.planningM2==null ? "No study overlap found" : "Neither layer crosses this lot";
  const kind=planned && studied ? "Both layers cross" : planned ? "A planning control crosses" : "The study crosses";
  if (s.footprintM2==null) return kind+" the lot. Building overlap is unknown.";
  if (positive(s.studyBuildingM2) || positive(s.planningBuildingM2)) {
    if (positive(s.studyBuildingM2) && positive(s.planningBuildingM2)) return "Both layers intersect a mapped building.";
    return positive(s.studyBuildingM2) ? "The study intersects a mapped building." : "A planning control intersects a mapped building.";
  }
  return kind+" the lot outside the mapped building.";
}

export default function FloodMeasures({assessment,compact=false}:{assessment:Assessment;compact?:boolean}) {
  const {site:s,release:r}=assessment;
  const codes=[...new Set(s.controls.map(c=>c.code))].join(", ");
  const sources=[...new Set(s.studies.map(c=>c.source==="Underground Drains" ? "Underground drains" : "Waterways"))];
  const studies=[...new Set(s.studies.map(c=>c.name+(c.date ? " · "+c.date.slice(0,4) : "")))];
  const row=(name:string,key:string,value:number|null|undefined,building:number|null|undefined,detail:string)=>
    <tr><th scope="row"><span className={styles.swatch} style={{background:key}}/>{name}
      {detail && <small>{detail}</small>}</th>
      <td>{value==null ? "Unknown" : <>{format(value*100/s.lotM2,"%")}<small>{metres(value)}</small></>}</td>
      <td>{metres(building)}</td></tr>;
  return <div className={styles.floodTable}>
    {!compact && <h3>{conclusion(assessment)}</h3>}
    <table aria-label="Flood map intersections"><thead><tr><th>Layer</th><th>Lot</th><th>Building</th></tr></thead>
      <tbody>
        {row("Planning","#d43b65",s.planningM2,s.planningBuildingM2,codes)}
        {r.study && row("1% AEP study","#0476c9",s.studyM2,s.studyBuildingM2,sources.join(" + "))}
      </tbody>
    </table>
    {!r.study && <p>Only the planning layer is installed. Study overlap is unknown.</p>}
    {positive(s.planningM2) && positive(s.studyM2) && <p>The layers share <strong>{metres(s.commonM2)}</strong> on this lot.
      Their combined area is <strong>{metres(s.eitherM2)}</strong>.</p>}
    {s.footprintM2==null && <p className={styles.notice}>{s.status==="shared_site" ? "This site is shared." :
      s.status==="boundary_review" ? "The building boundary needs review." : "No supported building outline is available."}
      {positive(s.candidateStudyM2) && " An unconfirmed shape crosses "+metres(s.candidateStudyM2)+" of the study. It is excluded from building totals."}</p>}
    {s.checks.includes("tiny") && <p className={styles.notice}>One clip is under 1 m². Check the source boundaries.</p>}
    {!compact && <>
      <p>{studies.length>0 && studies.join(", ")+". "}These are map intersections. Depth, floor flooding and safety remain unknown.</p>
      <details className={styles.details}><summary>Sources and interpretation</summary>
        <p>Vicmap planning overlays and zones, retrieved {r.planningDate}. Only the part inside this outline is measured.</p>
        {!!r.study && <p><a href={r.studyUrl}>Melbourne Water 1% annual exceedance probability study</a>, existing conditions.
          {s.studies.length===0 && " A missing match cannot confirm study coverage."}</p>}
        {s.studies.map(c=><p key={c.objectId}>{c.name} · {c.studyId} · {c.source} · feature {c.objectId}.
          {c.date && " Dated "+c.date+"."}{c.accepted && " Accepted "+c.accepted+"."}{c.repaired && " Geometry repaired for clipping."}</p>)}
        {positive(s.footprintM2) && <p>Supported building footprint inside the lot, {metres(s.footprintM2)}. Roof overhangs are excluded.</p>}
        <a href="https://www.melbournewater.com.au/building-and-works/flooding-information-and-advice">Check official flood advice</a>
      </details>
    </>}
  </div>;
}
