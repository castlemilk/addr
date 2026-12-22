import Link from "next/link";
import { ArrowUpRight, ChevronLeft, ChevronRight, House, Layers, Trees } from "lucide-react";
import { useState } from "react";
import { sitesLink } from "@/lib/explorer/street";
import type { StreetSample, StreetSite } from "@/lib/neighbourhood-sample";
import styles from "./showcase.module.css";

const filters = [
  { label: "All matched roofs", icon: Layers, includes: () => true },
  { label: "Footprint of 200 m² or more", icon: House, includes: (site: StreetSite) => site.area >= 200 },
  { label: "Tree crowns on the lot", icon: Trees, includes: (site: StreetSite) => site.trees.length > 0 },
];

export default function Neighbourhood({ sample }: { sample: StreetSample }) {
  const { sites, background, context, illustrated } = sample;
  const [filter, setFilter] = useState(0);
  const [selected, setSelected] = useState(() => sites.find(s => s.name === "17 Aintree Street") ?? sites[0]);
  const matches = sites.filter(filters[filter].includes);
  const site = matches.includes(selected) ? selected : matches[0];
  const index = matches.indexOf(site);
  function step(offset: number) {
    setSelected(matches[(index + offset + matches.length) % matches.length]);
  }
  return <section id="neighbourhood" aria-labelledby="district-heading" className={styles.neighbourhood}>
    <div className={styles.layout}>
      <div className={styles.description}>
        <h2 id="district-heading">Which sites fit the brief?</h2>
        <p>Filter this street by roof area or trees. Open a lot on the district map to compare mapped flood areas, slope, canopy and nature strips. Draw your own area and export the matching sites.</p>
        <div role="group" className={styles.filters} aria-label="Filter the neighbourhood">
          {filters.map(({label, icon: Icon, includes}, i) => {
            const count = sites.filter(includes).length;
            return <button key={label} aria-pressed={filter === i} aria-controls="street-preview"
              disabled={!count} onClick={() => setFilter(i)}>
              <Icon size={19} aria-hidden/>{label}<span>{count}</span>
            </button>;
          })}
        </div>
        <div className={styles.siteLinks}>
          <Link className={styles.action} href={sitesLink(site.pfi ? "vicmap-addr-"+site.pfi : undefined)+"&clips=1"}
            prefetch={false}>Explore the district map <ArrowUpRight size={18} aria-hidden/></Link>
          <Link className={styles.action} href={site.pfi ? `/mooroolbark?pfi=${site.pfi}` : "/mooroolbark"}
            prefetch={false}>Mooroolbark register <ArrowUpRight size={16} aria-hidden/></Link>
        </div>
      </div>
      <figure className={styles.street} id="street-preview">
        <div className={styles.atlas}>
          <div className={styles.atlasTitle}><span>{illustrated ? "Illustrative street" : "Mooroolbark VIC"}</span>
            <span aria-live="polite">{matches.length} of {sites.length} lots</span></div>
          <svg viewBox="0 0 300 200" role="group" aria-label="Neighbourhood lots. Use the previous and next buttons to select a match.">
            <path d={background} fill="#f0f5f2" stroke="#c4d5d0" strokeWidth=".44" />
            <path d={context} fill="#d6e2df" stroke="#c2d4cf" strokeWidth=".4" />
            {[...sites.filter(s => s !== site), site].map(s => {
              const active = site === s, enabled = matches.includes(s);
              return <g key={s.pfi ?? s.name} className={styles.lot} data-active={active} data-enabled={enabled}
                onClick={enabled ? () => setSelected(s) : undefined} fillRule="evenodd">
                <title>{s.name}</title>
                <path d={s.lot} strokeWidth=".45"/>
                <path d={s.roof} strokeWidth=".45"/>
                {s.trees.map((path, i) => <path key={i} d={path} strokeWidth=".37"/>)}
                {active && <path className={styles.rim} d={s.lot} strokeWidth="1.1"/>}
              </g>;
            })}
          </svg>
        </div>
        <figcaption>
          <div aria-live="polite" aria-atomic>
            <strong>{site.url ? <Link href={site.url} prefetch={false}>{site.name} <ArrowUpRight size={16} aria-hidden/></Link> : site.name}</strong>
            <span>{site.area.toFixed(1)} m² footprint · {site.trees.length ? `${site.trees.length} tree crown${site.trees.length === 1 ? "" : "s"}` : "No crowns detected"}</span>
          </div>
          <button disabled={matches.length < 2} aria-label="Previous matching lot" onClick={() => step(-1)}><ChevronLeft size={20}/></button>
          <button disabled={matches.length < 2} aria-label="Next matching lot" onClick={() => step(1)}><ChevronRight size={20}/></button>
        </figcaption>
      </figure>
    </div>
  </section>;
}
