import Link from "next/link";
import type { Metadata } from "next";
import { daylightFonts } from "@/lib/daylight-fonts";
import PageNote from "@/components/shell/PageNote";
import SiteHeader from "@/components/shell/SiteHeader";
import { districtView, roofDescription } from "@/lib/mooroolbark";
import { districtIdentity, DISTRICT, explorerLink } from "@/lib/explorer/street";
import { PropertyPhoto } from "./PropertyPhoto";
import "./suburb.css";

export const dynamic = "force-dynamic";
export const metadata: Metadata = {
  title: "Mooroolbark property coverage | addr",
};
const fmt = (n: number) => n.toLocaleString("en-AU");
const zoneName = (s: string) =>
  ({
    residential: "Residential",
    commercial: "Commercial",
    education: "Education",
    industrial: "Industrial",
    mixed_use: "Mixed use",
    split_or_partial: "Split or partial coverage",
    uncovered: "No coverage",
    no_matched_lot: "No matched lot",
    other: "Other zones",
  })[s] ?? s;
const pretty = (name: string) =>
  name
    .replace(/ MOOROOLBARK 3138$/i, "")
    .toLowerCase()
    .replace(/\b[a-z]/g, (c) => c.toUpperCase());
const pct = (v: number | null) =>
  v == null ? "Unknown" : v === 1 ? "100%" : `${Math.floor(v * 100)}%`;
const href = (q: string, page: number, pfi?: number) => {
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (page > 1) params.set("page", String(page));
  if (pfi) params.set("pfi", String(pfi));
  return `/mooroolbark${params.size ? "?" + params : ""}`;
};

export default async function Mooroolbark({
  searchParams,
}: {
  searchParams: Promise<{ q?: string; pfi?: string; page?: string }>;
}) {
  const p = await searchParams,
    q = String(p.q || "")
      .trim()
      .slice(0, 120);
  const id =
    p.pfi === undefined
      ? undefined
      : /^[1-9]\d{0,10}$/.test(p.pfi)
        ? Number(p.pfi)
        : -1;
  const d = districtView(
    q,
    id,
    Math.max(1, Math.min(100000, Number.parseInt(String(p.page), 10) || 1)),
  );
  return (
    <div className={`mb-work daylight-tool ${daylightFonts}`}>
      <SiteHeader active="Suburbs"/>
      <main>
      <div className="mb-content">
        <header className="mb-heading">
          <div>
            <p>Property coverage</p>
            <h1>Mooroolbark</h1>
          </div>
          <span>Victoria 3138</span>
        </header>
        {!d ? (
          <PageNote art="map-and-compass" heading="h2" title="The register isn’t installed" links={[["Open the property map","/map"],["How a roof is measured","/measured"]]}>
            <p>This copy of addr doesn’t have the Mooroolbark property register, so there are no lots or roofs to show here.</p></PageNote>
        ) : (
          <>
            <div className="mb-map-link">
              <Link href="/mooroolbark/map">
                Explore coverage on the suburb map
              </Link>
              {" · "}
              <Link href={`/explore?view=area&suburb=${DISTRICT}&metric=strip`}>Compare nature strips</Link>
              {" · "}
              <Link href="/suburbs/vic/mooroolbark/scan">How sure the scan is</Link>
            </div>
            <dl className="mb-stats">
              <div>
                <dt>Active numbered addresses</dt>
                <dd>{fmt(d.totals.numbered)}</dd>
              </div>
              <div>
                <dt>Linked property outlines</dt>
                <dd>{fmt(d.totals.parcels)}</dd>
              </div>
              <div>
                <dt>With roof evidence on the site</dt>
                <dd>{fmt(d.totals.evidence)}</dd>
              </div>
              <div>
                <dt>One roof supported by both sources</dt>
                <dd>{fmt(d.totals.agreement)}</dd>
              </div>
            </dl>
            <div className="mb-columns">
              <aside className="mb-index">
                <form action="/mooroolbark">
                  <label htmlFor="suburb-address">Find an address</label>
                  <div>
                    <input
                      name="q"
                      id="suburb-address"
                      defaultValue={q}
                      placeholder="Street, number or unit"
                    />
                    <button>Search</button>
                  </div>
                </form>
                <p className="mb-count">
                  {fmt(d.count)} {d.count === 1 ? "record" : "records"}
                  {d.pages > 1 && ` · Page ${d.page} of ${d.pages}`}
                </p>
                <ul>
                  {d.list.map((r) => (
                    <li key={r.pfi}>
                      <Link
                        href={href(q, d.page, r.pfi)}
                        aria-current={
                          r.pfi === d.site?.pfi ? "page" : undefined
                        }
                      >
                        <span>{pretty(r.title)}</span>
                        <small>
                          {!r.active
                            ? "Proposed"
                            : !r.numbered
                              ? "Unnumbered site"
                              : roofDescription(r.landUse ?? r.address_result)}
                        </small>
                      </Link>
                    </li>
                  ))}
                </ul>
                <nav className="mb-pager" aria-label="Address results">
                  {d.page > 1 && (
                    <Link href={href(q, d.page - 1)}>Previous</Link>
                  )}
                  {d.page < d.pages && (
                    <Link href={href(q, d.page + 1)}>Next</Link>
                  )}
                </nav>
              </aside>
              <section className="mb-detail" aria-label="Selected property">
                {d.site && d.drawing ? (
                  <>
                    <p className="mb-status">
                      {!d.site.active
                        ? "Proposed address"
                        : !d.site.numbered
                          ? "Unnumbered site"
                          : roofDescription(d.landUse?.kind ?? d.site.address_result)}
                    </p>
                    <h2>{pretty(d.site.title)}</h2>
                    {!!d.site.active && !!d.site.numbered && <div className="mb-map-link">
                      <Link prefetch={false} href={explorerLink(districtIdentity(d.site.pfi))}>Explore property data</Link>
                    </div>}
                    {d.site.active && d.site.surface !== null ? (
                      <PropertyPhoto key={d.site.pfi} drawing={d.drawing} />
                    ) : (
                      <p>
                        {!d.site.active
                          ? "Vicmap lists this address as proposed. A current building assignment requires further evidence."
                          : "The official address is available. Its property outline still needs reconciliation."}
                      </p>
                    )}
                    <dl className="mb-details">
                      <div>
                        <dt>Vicmap address</dt>
                        <dd>{d.site.pfi}</dd>
                      </div>
                      <div>
                        <dt>Vicmap property</dt>
                        <dd>
                          {d.site.government_property.replace("VIC:", "")}
                        </dd>
                      </div>
                      {d.site.surface !== null && (
                        <>
                          <div>
                            <dt>Property covered by roof imagery</dt>
                            <dd>{pct(d.site.frame_coverage)}</dd>
                          </div>
                          <div>
                            <dt>Property covered by the tree scan</dt>
                            <dd>{pct(d.site.canopy_coverage)}</dd>
                          </div>
                        </>
                      )}
                    </dl>
                    {d.landUse && (
                      <p>
                        {d.landUse.summary}{" "}
                        <a href={d.landUse.source}>Land-use evidence</a>
                        {" · "}
                        <a href={`https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item=${d.landUse.fieldworkItem}`}>Fieldwork review</a>
                      </p>
                    )}
                    {d.site.zone_context && (
                      <p>
                        Planning context · {zoneName(d.site.zone_context)}{" "}
                        {d.site.zone_codes &&
                          JSON.parse(d.site.zone_codes).join(", ")}
                      </p>
                    )}
                    {d.shared && !d.premises.length && (
                      <p>
                        {d.shared === "commercial_row"
                          ? "Both sources show a continuous roof across separately bounded commercial properties."
                          : "A continuous roof spans separate unit properties here."}{" "}
                        An individual tenancy needs independent evidence.
                      </p>
                    )}
                    {d.cover?.reviewOnly && (
                      <p>
                        A lower-scoring aerial detection overlaps the mapped
                        building here. Turn on <b>Review proposal</b> to inspect
                        the suggested {fmt(Math.round(d.cover.area))} m² of
                        roof-covered land.
                      </p>
                    )}
                    {d.reviewUrl && (
                      <p>
                        <a className="mb-local" href={d.reviewUrl}>
                          Review this shop or unit in Fieldwork ↗
                        </a>
                      </p>
                    )}
                    {d.premises.map((group) => (
                      <details key={group.id} className="mb-buildings">
                        <summary>
                          {group.proposed ? "Proposed shared roof" : "Shared roof"} ·{" "}
                          {group.others.length + 1} addresses
                        </summary>
                        <p>
                          The mapped building and aerial roof both cover about{" "}
                          {fmt(Math.round(group.area))} m² of this property.{" "}
                          {d.drawing?.outlines.some((o) => o.kind === "sharedAerial") &&
                            <>Turn on <b>Aerial roof over this property</b> to see where the roof extends beyond their overlap. </>}
                          Tenancy boundaries need separate evidence.
                        </p>
                        <ul>
                          {group.others.map((other) => (
                            <li key={other.pfi}>
                              <Link href={`/mooroolbark?pfi=${other.pfi}`}>
                                {pretty(other.title)}
                              </Link>
                            </li>
                          ))}
                        </ul>
                      </details>
                    ))}
                    {d.cover && !d.cover.reviewOnly && (
                      <p>
                        The mapped footprint and aerial roof both cover about{" "}
                        {fmt(Math.round(d.cover.area))} m² (
                        {Math.round(d.cover.share * 100)}%) of this property. A
                        whole-roof assignment remains open.
                      </p>
                    )}
                    {d.buildings.length > 0 && (
                      <details className="mb-buildings">
                        <summary>
                          {d.buildings.length}{" "}
                          {d.buildings.length === 1
                            ? "building matches"
                            : "buildings match"}{" "}
                          across the property map and aerial imagery
                        </summary>
                        <ol>
                          {d.buildings.map((b, i) => (
                            <li key={b.scene + b.object_id}>
                              <Link
                                href={`/scenes?scene=${encodeURIComponent(b.scene)}&object=${encodeURIComponent(b.object_id)}&kind=building&status=all&layer=model`}
                              >
                                Building {i + 1} ·{" "}
                                {Math.round(b.agreement * 100)}% outline overlap
                              </Link>
                            </li>
                          ))}
                        </ol>
                      </details>
                    )}
                    {d.crownCount !== null && (
                      <p>
                        {fmt(d.crownCount)} tree{" "}
                        {d.crownCount === 1
                          ? "crown overlaps"
                          : "crowns overlap"}{" "}
                        this property in the selected tree scan.{" "}
                        <Link
                          href={`/scenes?scene=${encodeURIComponent(d.treeScene!)}&kind=tree&layer=model&status=all`}
                        >
                          Inspect the tree scan
                        </Link>
                      </p>
                    )}
                    {d.local && (
                      <Link
                        className="mb-local"
                        href={`/map?address=${d.local.local_id}&addressUuid=${encodeURIComponent(d.local.local_uuid)}`}
                      >
                        Open address on the main map
                      </Link>
                    )}
                  </>
                ) : (
                  <p role="status">
                    {id !== undefined
                      ? "This address identifier was not found in the suburb register."
                      : "No matching addresses."}
                  </p>
                )}
              </section>
            </div>
            <details className="mb-zones">
              <summary>Compare roofs by planning zone</summary>
              <p>
                Counts use active numbered addresses. Zoning describes the land.
                Fieldwork review establishes the use of an individual building.
              </p>
              <table>
                <thead>
                  <tr>
                    <th scope="col">Planning zone</th>
                    <th scope="col">Addresses</th>
                    <th scope="col">On-site roof evidence</th>
                    <th scope="col">Two sources agree</th>
                  </tr>
                </thead>
                <tbody>
                  {d.zones.map((z) => (
                    <tr key={z.context}>
                      <th scope="row">{zoneName(z.context)}</th>
                      <td>{fmt(z.total)}</td>
                      <td>{fmt(z.evidence)}</td>
                      <td>{fmt(z.agreement)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
            <footer>
              Counts above use active numbered addresses. The register also
              contains {fmt(d.totals.other)} active unnumbered {d.totals.other === 1 ? "site" : "sites"} and{" "}
              {fmt(d.totals.proposed)} proposed {d.totals.proposed === 1 ? "address" : "addresses"}.
              <div>
                <a href="https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-address">
                  Vicmap Address
                </a>
                <a href="https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-property">
                  Vicmap Property
                </a>
                <a href="https://github.com/microsoft/GlobalMLBuildingFootprints">
                  Microsoft Building Footprints
                </a>
                <a href="https://www.planning.vic.gov.au/planning-schemes/using-vicplan">
                  VicPlan zoning
                </a>
              </div>
            </footer>
          </>
        )}
      </div>
      </main>
    </div>
  );
}
