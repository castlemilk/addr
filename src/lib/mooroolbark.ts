import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { MultiPolygon, Polygon } from "geojson";
import type { PropertyMapping } from "./property-register";
import type { Address } from "./geo-engine";
import { horizontalMetres } from "./geodesy";
import { checkPin, type SitePinCheck } from "./pin-check";
import { compareSurroundings, surroundingsAt, type PinContext } from "./surroundings";
import reviewedLandUse from "../../docs/mooroolbark-residential/reviewed-land-use.json";

export const districtFile = path.join(
  process.cwd(),
  "data/property-register/mooroolbark/current.sqlite",
);
const file = districtFile;
const useByAddress = new Map(reviewedLandUse.map((record) => [record.pfi, record]));

export function landUseFor(pfi: number, property: string) {
  const record = useByAddress.get(pfi);
  return record?.property === property ? record : undefined;
}
type Boundary = Polygon | MultiPolygon;
export type CoveragePoint = [number, string, number, number, string, number];
export type SuburbMap = { boundary: Boundary; points: CoveragePoint[] };

export function districtMap(): SuburbMap | null {
  if (!existsSync(file)) return null;
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    const boundary = JSON.parse(
      String(
        db.prepare("SELECT payload FROM metadata WHERE name='boundary'").get()
          ?.payload,
      ),
    ) as Boundary;
    const rows = db
      .prepare(
        `SELECT pfi,title,lon,lat,government_property,zone_context,CASE WHEN address_result='both_sources' THEN 2 WHEN roof_evidence THEN 1 ELSE 0 END grade
      FROM coverage WHERE active AND numbered ORDER BY pfi`,
      )
      .all();
    const points: CoveragePoint[] = rows.map((r) => [
      Number(r.pfi),
      String(r.title),
      Number(r.lon),
      Number(r.lat),
      String(r.zone_context ?? "no_matched_lot"),
      landUseFor(Number(r.pfi), String(r.government_property))?.dwellingRoofApplicable === false ? 3 : Number(r.grade),
    ]);
    return { boundary, points };
  } finally {
    db.close();
  }
}
export type Point2 = [number, number];
export type Outline = {
  kind: "property" | "mapped" | "aerial" | "sharedAerial" | "tree" | "cover" | "proposal" | "priorPortion" | "neighbours" | "corrected" | "earlierReview";
  geometry: Boundary;
  title?: string;
};
export type SourceImage = {
  scene: string;
  image_sha: string;
  corners: Point2[];
  w: number;
  h: number;
};
export type RoofGraph = {
  vertices: Point2[];
  faces: number[][];
  edges: { a: number; b: number; kind: "ridge" | "hip" | "valley" }[];
  scene: string;
  objectId: string;
  form: string | null;
  uncertain: boolean;
};
type Site = {
  pfi: number;
  title: string;
  street: string;
  unit: string;
  numbered: number;
  active: number;
  government_property: string;
  lat: number;
  lon: number;
  surface: number | null;
  zone_context: string | null;
  zone_codes: string | null;
  status: string;
  mapped: number;
  photographed: number;
  frame_coverage: number | null;
  canopy_coverage: number | null;
  scene: string | null;
  address_result: string | null;
  mapped_id: string | null;
  aerial_id: string | null;
  iou: number | null;
};
type Listed = Pick<
  Site,
  "title" | "pfi" | "active" | "numbered" | "government_property" | "address_result"
>;
type Totals = {
  numbered: number;
  parcels: number;
  evidence: number;
  agreement: number;
  scanned: number;
  other: number;
  proposed: number;
};
export type DistrictDrawing = {
  outlines: Outline[];
  pin: Point2;
  image: SourceImage | null;
  graph: RoofGraph | null;
  detailPhoto?: DetailPhoto;
};
type DetailPhoto = { data: string; x: number; y: number; w: number; h: number; label: string };
type LocalMap = { local_id: number; local_uuid: string };
type SharedPremises = {
  id: string;
  proposed: boolean;
  area: number;
  others: { pfi: number; title: string }[];
};

function verifiedReview(
  site: Site,
  scene: string,
  geometry: string,
  source: Record<string, unknown> | undefined,
  frontageGroup?: string,
) {
  if (!source) return null;
  const filename = path.join(path.dirname(file), frontageGroup ? "commercial-frontage-fieldwork.json" : "commercial-fieldwork.json");
  let release;
  try {
    release = JSON.parse(readFileSync(filename, "utf8"));
  } catch {
    return null;
  }
  const row = release?.items?.[site.pfi];
  if (
    !row ||
    release.project !== "mooroolbark-review" ||
    !new RegExp(`^commercial-${frontageGroup ? "frontage" : "roof"}-${site.pfi}-[a-f0-9]{12}$`).test(row.item) ||
    (frontageGroup && row.group !== frontageGroup) ||
    row.property !== site.government_property ||
    row.scene !== scene ||
    row.image !== source.image_sha ||
    row.model !== source.signature ||
    row.geometry !== createHash("sha256").update(geometry).digest("hex")
  )
    return null;
  return `https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item=${row.item}`;
}

function verifiedCorrection(
  site: Site, scene: string, group: string, member: string,
  source: Record<string, unknown>, originalUrl: string,
): { url: string; geometry: Boundary; earlier: Boundary; photo?: DetailPhoto } | null {
  const origin = "https://fieldwork-annotations.ben-ebsworth.workers.dev";
  try {
    const row = JSON.parse(readFileSync(path.join(path.dirname(file), "commercial-corrections", site.pfi + ".json"), "utf8"));
    const p = row.feature.properties;
    if (row.origin !== origin || row.project !== "mooroolbark-review" || row.scene !== scene ||
        row.feature.id !== site.pfi || p.group !== group || p.property !== site.government_property ||
        p.imageSha256 !== source.image_sha || p.modelSignature !== source.signature ||
        p.originalGeometrySha256 !== createHash("sha256").update(member).digest("hex") ||
        p.trainingEligible !== false || p.humanApproval !== false ||
        new URL(originalUrl).searchParams.get("item") !== `commercial-roof-${site.pfi}-${p.baselineProposalId.slice(0,12)}` ||
        !new RegExp(`^commercial-correction-${site.pfi}-[a-f0-9]{12}$`).test(row.item) ||
        ![row.feature.geometry, row.earlierGeometry].every(g => ["Polygon","MultiPolygon"].includes(g?.type))) return null;
    const image = row.photo;
    const photo = image && image.data?.startsWith("data:image/webp;base64,") &&
      [image.x,image.y,image.w,image.h].every(Number.isInteger) &&
      image.x >= 0 && image.y >= 0 && image.w > 0 && image.h > 0 &&
      image.x + image.w <= Number(source.w) && image.y + image.h <= Number(source.h) ? image : undefined;
    return { url: `${origin}/?project=mooroolbark-review&item=${row.item}`,
      geometry: row.feature.geometry, earlier: row.earlierGeometry, photo };
  } catch {
    return null;
  }
}
type ZoneRow = {
  context: string;
  total: number;
  evidence: number;
  agreement: number;
};

export function roofDescription(status: string | null) {
  switch (status) {
    case "registered_reserve":
      return "Registered reserve · owner unconfirmed";
    case "municipal_reserve":
      return "Municipal reserve · public open space";
    case "multi_unit_parent":
      return "Parent address · multiple dwellings";
    case "common_access":
      return "Common property · shared access";
    case "both_sources":
      return "Mapped building and aerial roof agree";
    case "aerial_only":
      return "One roof candidate from aerial imagery";
    case "mapped_only":
      return "One candidate from mapped footprints";
    case "disagree":
      return "The two roof outlines disagree";
    case "several":
      return "Several possible roof outlines";
    case "site_only":
      return "Individual address assignment needs review";
    case "incomplete":
      return "Partial roof imagery";
    default:
      return "Roof assignment needs review";
  }
}

export function officialAddress(id: number): Address | null {
  if (!existsSync(file)) return null;
  const db = new DatabaseSync(file, { readOnly:true });
  try {
    return (db.prepare(`SELECT r.address_id id,r.uuid,r.full_address,r.lat,r.lon,r.state,r.suburb,
      o.unit,o.number,o.street,'3138' postcode FROM record r JOIN official o ON o.pfi=r.address_id
      WHERE o.active AND o.numbered AND o.pfi=? AND r.uuid=?`).get(id,"vicmap-addr-"+id) as unknown as Address) ?? null;
  } finally { db.close(); }
}

/** Compare a previously unresolved local pin without assigning the Vicmap
 * record to it. Unit, number and street are separate fields in both sources,
 * even where the labels use different unit conventions. */
export function districtAlternative(address:Address,title:string,surfaceKey:string,database=file):SitePinCheck["vicmapAlternative"] {
  if (address.state!=="VIC" || address.suburb?.toUpperCase()!=="MOOROOLBARK" || address.postcode!=="3138" ||
    !address.street || !address.number || !existsSync(database)) return;
  const db = new DatabaseSync(database, { readOnly:true });
  try {
    const rows=db.prepare(`SELECT r.address_id id,r.uuid,r.full_address,r.lat,r.lon,r.state,r.suburb,
      o.government_property,r.property_ids,s.geometry
      FROM local_link l JOIN official o ON o.street=? AND o.number=? AND coalesce(o.unit,'')=?
      JOIN record r ON o.pfi=r.address_id AND r.uuid='vicmap-addr-' || o.pfi AND r.full_address=o.title
      LEFT JOIN property p ON p.id=o.government_property LEFT JOIN surface s ON s.id=p.surface
      WHERE l.reason='position_conflict' AND l.pfi IS NULL AND l.local_uuid=? AND l.local_id=?
        AND l.full_address=? AND l.lat=? AND l.lon=? AND o.active AND o.numbered AND o.inside_boundary
        AND r.suburb='MOOROOLBARK' AND r.state='VIC' LIMIT 2`)
      .all(address.street,address.number,address.unit ?? "",address.uuid,address.id,address.full_address,address.lat,address.lon) as unknown as (Address & {government_property:string;property_ids:string;geometry:string|null})[];
    const other=rows[0];
    if (rows.length!==1 || other.government_property!==title || !other.geometry) return;
    const ids=JSON.parse(other.property_ids);
    if (!Array.isArray(ids) || ids.length!==1 || ids[0]!==title ||
        createHash("sha256").update(other.geometry).digest("hex")!==surfaceKey) return;
    const position=checkPin(other,[JSON.parse(other.geometry)]);
    if(position?.relation!=="inside")return;
    const {id,uuid,full_address:name,lon,lat}=other;
    const distance=horizontalMetres([address.lon,address.lat],[lon,lat]);
    return {address:{id,uuid,name,lon,lat,state:"VIC",suburb:"MOOROOLBARK",postcode:"3138"},
      separationM:Math.round(distance*1000)/1000,edgeDistanceM:position.edgeDistanceM};
  } finally { db.close(); }
}

// Start only from unresolved pairs in this district release. A title can be
// repeated across units, so require an unambiguous street, number and unit
// before running the same title, geometry and pin checks as the forward link.
export function localConflict(address:Address,geo:DatabaseSync,database=file):Address|undefined {
  if(!address.street || !address.number || !existsSync(database))return;
  const db=new DatabaseSync(database,{readOnly:true});
  try {
    const conflicts=db.prepare("SELECT local_uuid FROM local_link WHERE reason='position_conflict' AND pfi IS NULL").all();
    if(!conflicts.length)return;
    const local=geo.prepare(`SELECT id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon
      FROM addresses WHERE uuid IN (SELECT value FROM json_each(?))
        AND street=? AND number=? AND coalesce(unit,'')=? LIMIT 2`)
      .all(JSON.stringify(conflicts.map(c=>c.local_uuid)),address.street,address.number,address.unit ?? "") as unknown as Address[];
    if(local.length===1)return local[0];
  } finally { db.close(); }
}

export async function compareDistrictPin(address:Address,mapping:PropertyMapping,local:PinContext,selectedVicmap?:PinContext):Promise<SitePinCheck|undefined> {
  const {pinCheck,surfaceKey,propertyIds}=mapping;
  if (pinCheck?.relation==="outside" && surfaceKey && propertyIds.length===1) {
    try {
      const vicmapAlternative=districtAlternative(address,propertyIds[0],surfaceKey);
      if(vicmapAlternative){
        if(local && vicmapAlternative.address){
          const vicmap=selectedVicmap ?? await surroundingsAt(vicmapAlternative.address);
          vicmapAlternative.nearby=compareSurroundings(local,vicmap);
        }
        return {...pinCheck,vicmapAlternative};
      }
    } catch {
      // The independent local measurement survives an unavailable district release.
    }
  }
  return pinCheck;
}

/** A shared street location can have several active unit or parcel records. */
export function districtPin(address: Address, allUnits: boolean) {
  const db = new DatabaseSync(file, { readOnly:true });
  try {
    const matches = db.prepare(`SELECT r.address_id AS id, r.uuid, r.full_address
      FROM record r JOIN official o ON o.pfi=r.address_id
      WHERE o.active AND o.numbered AND r.lat=? AND r.lon=?
        AND r.uuid='vicmap-addr-' || o.pfi ORDER BY r.address_id`)
      .all(address.lat,address.lon) as Pick<Address,"id"|"uuid"|"full_address">[];
    const count = matches.length;
    return { count, options:count < 2 ? [] : allUnits ? matches : matches.slice(0,6) };
  } finally { db.close(); }
}

export function mooroolbarkForLocal(address: Address, official = false) {
  if (
    address.state !== "VIC" ||
    address.suburb?.toUpperCase() !== "MOOROOLBARK" ||
    !existsSync(file)
  )
    return null;
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    const row = db
      .prepare(
        `SELECT c.pfi,c.government_property,c.address_result,c.zone_codes,a.geometry,a.scene,a.object_id,i.image_sha,i.signature
      FROM coverage c LEFT JOIN aerial a ON a.id=c.aerial_id AND c.address_result='both_sources'
      LEFT JOIN imagery i ON i.scene=a.scene
      WHERE c.pfi=${official ? "?" : `(SELECT pfi FROM local_link l
        WHERE l.local_uuid=? AND l.local_id=? AND l.full_address=? AND l.lat=? AND l.lon=?)`}`,
      )
      .get(...(official ? [address.id] : [address.uuid,address.id,address.full_address,address.lat,address.lon]));
    if (!row) return null;
    const landUse = landUseFor(Number(row.pfi), String(row.government_property));
    return {
      pfi: Number(row.pfi),
      zoneCodes: row.zone_codes ? JSON.parse(String(row.zone_codes)) as string[] : [],
      result: landUse?.kind ?? String(row.address_result ?? ""),
      scene: !landUse && row.scene ? String(row.scene) : null,
      capture: !landUse && row.scene && row.object_id && row.image_sha && row.signature ? {
        scene: String(row.scene), objectId: String(row.object_id),
        imageSha: String(row.image_sha), signature: String(row.signature),
      } : null,
      roof: !landUse && row.geometry
        ? (JSON.parse(String(row.geometry)) as Boundary)
        : null,
    };
  } finally {
    db.close();
  }
}

function coverageTotals(db: DatabaseSync) {
    const totals = db
      .prepare(
        `SELECT sum(active AND numbered) numbered,
      sum(active AND numbered AND surface IS NOT NULL) parcels, sum(active AND numbered AND roof_evidence) evidence,
      sum(active AND numbered AND address_result='both_sources') agreement, sum(active AND numbered AND frame_coverage=1) scanned,
      sum(active AND NOT numbered) other,sum(NOT active) proposed FROM coverage`,
      )
      .get() as Totals;
    const zones = db
      .prepare(
        `SELECT coalesce(zone_context,'no_matched_lot') context,count(*) total,sum(roof_evidence) evidence,
      sum(address_result='both_sources') agreement FROM coverage WHERE active AND numbered GROUP BY zone_context ORDER BY total DESC`,
      )
      .all() as ZoneRow[];
    return { totals, zones };
}

/** The register's own totals, or nothing where the register isn't installed. */
export function districtTotals() {
  if (!existsSync(file)) return null;
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    return coverageTotals(db);
  } finally {
    db.close();
  }
}

export function districtView(
  q: string,
  selected: number | undefined,
  page: number,
) {
  if (!existsSync(file)) return null;
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    const { totals, zones } = coverageTotals(db);
    const terms = q
      .trim()
      .toUpperCase()
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 12);
    const where = terms.length
      ? terms.map(() => "(instr(title,?)>0 OR instr(unit,?)>0)").join(" AND ")
      : "1=1";
    const params = terms.flatMap((t) => [t, t]);
    const count = Number(
      db
        .prepare(`SELECT count(*) AS n FROM official WHERE ${where}`)
        .get(...params)?.n ?? 0,
    );
    const length = 16;
    const currentPage = Math.max(1, Math.min(page, Math.ceil(count / length)));
    const list = db
      .prepare(
        `SELECT pfi,title,active,numbered,government_property,address_result FROM coverage WHERE ${where}
      ORDER BY active DESC, numbered DESC, street, CAST(number AS INTEGER), number, unit, pfi LIMIT ? OFFSET ?`,
      )
      .all(...params, length, (currentPage - 1) * length) as Listed[];
    const pfi =
      selected ??
      (q.trim() || currentPage > 1
        ? list[0]?.pfi
        : Number(
            db
              .prepare(
                "SELECT pfi FROM official WHERE active AND street='CAMBRIDGE ROAD' AND number='27' AND unit='' ORDER BY pfi LIMIT 1",
              )
              .get()?.pfi ?? list[0]?.pfi,
          ));
    const site = Number.isSafeInteger(pfi)
      ? (db.prepare("SELECT * FROM coverage WHERE pfi=?").get(pfi!) as
          Site | undefined)
      : undefined;
    const landUse = site?.active ? landUseFor(site.pfi, site.government_property) : undefined;
    let drawing: DistrictDrawing | null = null;
    let local: LocalMap | null = null;
    let shared: string | null = null;
    const premises: SharedPremises[] = [];
    let reviewUrl: string | null = null;
    let correctionPhoto: DetailPhoto | undefined;
    let sharedImage: string | null = null;
    const sharedObservations = new Set<string>();
    let cover:
      | {
          scene: string;
          area_m2: number;
          lot_share: number;
          geometry: string;
          review_only: number;
        }
      | undefined;
    let buildings: { scene: string; object_id: string; agreement: number }[] =
      [];
    let treeScene: string | null = null;
    let crownCount: number | null = null;
    if (site) {
      const outlines: Outline[] = [];
      const add = (kind: Outline["kind"], data: { geometry?: unknown }[]) => {
        for (const item of data)
          if (item.geometry)
            outlines.push({
              kind,
              geometry: JSON.parse(String(item.geometry)),
            });
      };
      if (site.surface !== null) {
        cover = db
          .prepare(
            "SELECT scene,area_m2,lot_share,geometry,review_only FROM roof_cover WHERE surface=?",
          )
          .get(site.surface) as typeof cover;
        if (cover) add(cover.review_only ? "proposal" : "cover", [cover]);
        if (cover?.review_only) {
          const source = db.prepare("SELECT image_sha,signature FROM imagery WHERE scene=?").get(cover.scene);
          reviewUrl = verifiedReview(site, cover.scene, cover.geometry, source);
        }
        if (db.prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='premise_member'").get()) {
          const groups = db.prepare(`SELECT g.id,g.review_only,g.aerial,m.geometry,m.area_m2,a.scene FROM premise_member m
            JOIN premise_roof g ON g.id=m.roof JOIN aerial a ON a.id=g.aerial WHERE m.pfi=? ORDER BY g.review_only,g.id`).all(site.pfi);
          const siblings = db.prepare(`SELECT o.pfi,o.title,m.geometry FROM premise_member m JOIN official o ON o.pfi=m.pfi
            WHERE m.roof=? AND o.pfi<>? ORDER BY o.street,cast(o.number AS INTEGER),o.number,cast(o.unit AS INTEGER),o.unit,o.pfi`);
          for (const g of groups) {
            sharedObservations.add(String(g.aerial));
            const others = siblings.all(g.id, site.pfi);
            premises.push({
              id: String(g.id),
              proposed: Boolean(g.review_only),
              area: Number(g.area_m2),
              others: others.map((other) => ({ pfi: Number(other.pfi), title: String(other.title) })),
            });
            for (const other of others) {
              outlines.push({ kind: "neighbours", title: String(other.title), geometry: JSON.parse(String(other.geometry)) });
            }
            if (cover?.review_only && reviewUrl && cover.scene === g.scene) {
              const source = db.prepare("SELECT image_sha,signature,w,h FROM imagery WHERE scene=?").get(g.scene);
              const correction = source && verifiedCorrection(site, cover.scene, String(g.id), String(g.geometry), source, reviewUrl);
              if (correction) {
                outlines.push({ kind: "earlierReview", geometry: correction.earlier }, { kind: "corrected", geometry: correction.geometry });
                reviewUrl = correction.url;
                correctionPhoto = correction.photo;
              }
            }
            if (!cover) {
              let kind: Outline["kind"] = g.review_only ? "proposal" : "cover";
              if (g.review_only) {
                const source = db.prepare("SELECT image_sha,signature FROM imagery WHERE scene=?").get(g.scene);
                const frontage = verifiedReview(site, String(g.scene), String(g.geometry), source, String(g.id));
                if (frontage) {
                  kind = "priorPortion";
                  reviewUrl = frontage;
                }
              }
              add(kind, [g]);
            }
            sharedImage ??= String(g.scene);
          }
        }
        add(
          "property",
          db
            .prepare("SELECT geometry FROM surface WHERE id=?")
            .all(site.surface),
        );
        add(
          "mapped",
          db
            .prepare(
              `SELECT geometry FROM footprint WHERE id IN
            (SELECT footprint FROM intersection WHERE surface=? AND share>=.5 UNION SELECT mapped FROM shared_roof WHERE surface=?)`,
            )
            .all(site.surface, site.surface),
        );
        const crossing = db
          .prepare(
            `SELECT h.relation,a.scene FROM shared_roof h LEFT JOIN aerial a ON a.id=h.aerial
          LEFT JOIN imagery i ON i.scene=a.scene WHERE h.surface=? ORDER BY (a.scene IS NULL),h.relation,i.resolution,a.score DESC,a.id LIMIT 1`,
          )
          .get(site.surface);
        if (crossing) {
          shared = String(crossing.relation);
          if (crossing.scene) sharedImage ??= String(crossing.scene);
        }
        buildings = db
          .prepare(
            `SELECT a.scene,a.object_id,b.agreement FROM site_building b JOIN aerial a ON a.id=b.aerial
          WHERE b.surface=? ORDER BY b.mapped`,
          )
          .all(site.surface) as typeof buildings;
      }
      const selectedRoof = site.aerial_id
        ? db
            .prepare("SELECT scene,object_id FROM aerial WHERE id=?")
            .get(site.aerial_id)
        : null;
      const scene = (cover?.review_only ? cover.scene : null) ??
        selectedRoof?.scene ?? sharedImage ?? cover?.scene ?? site.scene;
      const photo = scene
        ? db.prepare("SELECT * FROM imagery WHERE scene=?").get(scene)
        : null;
      const image: SourceImage | null = photo
        ? {
            scene: String(photo.scene),
            image_sha: String(photo.image_sha),
            corners: JSON.parse(String(photo.corners)),
            w: Number(photo.w),
            h: Number(photo.h),
          }
        : null;
      if (site.surface !== null) {
        if (image) {
          const observed = db.prepare(
            `SELECT id,geometry FROM aerial WHERE scene=? AND id IN
             (SELECT roof FROM aerial_site WHERE surface=? UNION SELECT aerial FROM shared_roof WHERE surface=?
              UNION SELECT value FROM json_each(?)) ORDER BY id`,
          ).all(image.scene, site.surface, site.surface, JSON.stringify([...sharedObservations]));
          for (const roof of observed)
            add(sharedObservations.has(String(roof.id)) ? "sharedAerial" : "aerial", [roof]);
        }
        const scan = db
          .prepare("SELECT scene FROM canopy_scan WHERE surface=?")
          .get(site.surface);
        if (scan) {
          treeScene = String(scan.scene);
          const crowns = db
            .prepare(
              "SELECT c.geometry FROM canopy_overlap o JOIN canopy c ON c.scene=o.scene AND c.object_id=o.object_id WHERE o.surface=?",
            )
            .all(site.surface);
          crownCount = crowns.length;
          add("tree", crowns);
        }
      }
      let graph: RoofGraph | null = null;
      if (site.address_result === "both_sources" && site.surface !== null) {
        const row = db
          .prepare(
            `SELECT g.geometry,g.form,g.uncertain,a.scene,a.object_id FROM site_graph sg
          JOIN roof_graph g ON g.roof=sg.roof JOIN aerial a ON a.id=g.roof WHERE sg.surface=?`,
          )
          .get(site.surface);
        if (row)
          graph = {
            ...JSON.parse(String(row.geometry)),
            form: row.form ? String(row.form) : null,
            uncertain: Boolean(row.uncertain),
            scene: String(row.scene),
            objectId: String(row.object_id),
          };
      }
      drawing = { pin: [site.lon, site.lat], image, outlines, graph, detailPhoto: correctionPhoto };
      // Several old records can share one official address. Only link a unique old identity.
      const choices = db
        .prepare(
          "SELECT local_id,local_uuid FROM local_link WHERE pfi=? ORDER BY local_id LIMIT 2",
        )
        .all(site.pfi) as LocalMap[];
      if (choices.length === 1) local = choices[0];
    }
    return {
      totals,
      zones,
      list: list.map((r) => ({
        ...r, landUse: r.active ? landUseFor(r.pfi, r.government_property)?.kind : undefined,
      })),
      count,
      page: currentPage,
      pages: Math.ceil(count / length),
      site,
      landUse,
      drawing,
      local,
      shared,
      premises,
      reviewUrl,
      cover: cover
        ? {
            area: cover.area_m2,
            share: cover.lot_share,
            reviewOnly: Boolean(cover.review_only),
          }
        : null,
      buildings,
      treeScene,
      crownCount,
    };
  } finally {
    db.close();
  }
}
