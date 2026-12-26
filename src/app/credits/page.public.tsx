import "../suburbs/suburbs.css";
import type { Metadata } from "next";
import Words,{ Part } from "@/components/public/Words";
import styles from "@/components/public/words.module.css";
import { printNotes } from "@/lib/community/landscapes";
import { dataCredits,licences,newsCredits } from "@/lib/public/credits";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Data credits | addr",description:"Where addr’s figures, maps, news and pictures come from, and the licence for each."};

const away={target:"_blank",rel:"noreferrer"};
const licence=(text:string)=>text.split(", ").map((name,i)=><span key={name}>{i>0 && ", "}{licences[name] ? <a href={licences[name]} {...away}>{name}</a> : name}</span>);

export default function Credits() {
  const data=dataCredits(),news=newsCredits(),schools=data.find(source=>source.id==="amenities");
  const pictures=[...new Map(Object.values(printNotes).flatMap(note=>note ? [[note.url,note] as const] : [])).values()];
  return <Words title="Data credits" lead="addr is built on work that others publish. This is who made it, and the licence they share it under.">
    <Part title="Figures and maps">
      <p>addr joins these by suburb, rounds them and draws them. Where a figure is worked out from a source and not copied, that’s addr’s work, not the publisher’s. None of these publishers endorses addr.</p>
      {data.length ? <dl className={styles.sources}>{data.map(source=><div key={source.id}>
        <dt>{source.url ? <a href={source.url} {...away}>{source.attribution}</a> : source.attribution}</dt>
        <dd>{licence(source.licence)}{source.vintage && " · "+source.vintage}</dd></div>)}</dl> : <p>No data is installed in this copy.</p>}
    </Part>
    {schools && <Part title="Schools and places">
      <p>Schools are counted from material on the <a href="https://www.acara.edu.au/" {...away}>ACARA website</a>, © Australian Curriculum, Assessment and Reporting Authority 2009 to present, unless otherwise indicated. It was downloaded for the {schools.vintage} edition and modified: addr shows only how many schools each suburb has. ACARA’s material is licensed under {licence("CC BY 4.0")}. ACARA doesn’t endorse addr or check how its material is used here.</p>
      <p>Shops, pubs, parks, libraries and stations are counted from <a href="https://www.openstreetmap.org/copyright" {...away}>OpenStreetMap</a>, © OpenStreetMap contributors. The counts are available under the same licence, {licence("ODbL")}.</p>
      <p>GP clinics, pharmacies and hospitals are counted from the National HealthDirect Health Facilities, © Commonwealth of Australia (<a href="https://www.ga.gov.au/" {...away}>Geoscience Australia</a>), under {licence("CC BY 4.0")}.</p>
    </Part>}
    <Part title="News">
      <p>Titles and short summaries link to the original. Each publisher keeps the rights that its own licence doesn’t give away.</p>
      {news.length ? <dl className={styles.sources}>{news.map(source=><div key={source.id}>
        <dt><a href={source.url} {...away}>{source.name}</a></dt>{source.credit && <dd>{source.credit}</dd>}</div>)}</dl> : <p>No news is installed in this copy.</p>}
    </Part>
    <Part title="Pictures and type">
      <p>The suburb pictures and small drawings were made with AI for addr. They aren’t photos, and no photo of a real street is used.</p>
      {pictures.length>0 && <p>The notes under some pictures draw on {pictures.map((note,i)=><span key={note.url}>{i>0 && ", "}<a href={note.url} {...away}>{note.publisher}</a></span>)}.</p>}
      <p>The type is Funnel Display and Funnel Sans, under the <a href="https://openfontlicense.org/" {...away}>SIL Open Font License</a>. Maps are drawn with <a href="https://leafletjs.com/" {...away}>Leaflet</a>.</p>
    </Part>
  </Words>;
}
