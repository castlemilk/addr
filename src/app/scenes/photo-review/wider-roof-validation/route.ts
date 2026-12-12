import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";

const report = path.join(process.cwd(), "docs/mooroolbark-residential/wider-valley-validation");
const surveyRoot = path.join(process.cwd(), ".run/wider-valley-validation");
const vicmapRoot = path.join(process.cwd(), ".run/mooroolbark-vicmap-local/chips");

export async function GET(request: Request) {
  const query = new URL(request.url).searchParams;
  const model = query.get("model");
  const trials = new Map([
    ["shadoweaves", "shadow-eaves"],
    ["layeredpitches", "layered-pitches"],
    ["sidepitches", "side-pitches"],
    ["jointpitches", "joint-pitches"],
    ["branchplanes", "branch-planes"],
    ["shadowplanes", "shadow-planes"],
    ["planeintersections", "plane-intersections"],
    ["valleystops", "valley-stops"],
    ["pitchmeetings", "pitch-meetings"],
    ["valleyrelease", "valley-release"],
    ["valleylayouts", "valley-layouts"],
    ["valleychoices", "valley-choices"],
    ["valleyoutlets", "valley-outlets"],
    ["valleyforks", "valley-forks"],
    ["selectedvalleys", "valley-selection"],
    ["firstvalley", "first-valley-junction"],
  ]);
  const folder = trials.get(model ?? "");
  const comparison = folder ? path.join(path.dirname(report), folder, model === "jointpitches" ? "review" : model === "branchplanes" ? "review-data" : "") : report;
  try {
    if (query.has("photo")) {
      const id = query.get("photo") ?? "";
      if (!/^(?:pfi-\d+|(?:edit-)?[a-f0-9]{16}|ID_[A-F0-9]{8}(?:-[A-F0-9]{4}){3}-[A-F0-9]{12})$/.test(id))
        return new Response("Unknown roof", { status: 404 });
      const fresh = (model === "layeredpitches" || model === "sidepitches" || model === "jointpitches" || model === "branchplanes" || model === "shadowplanes" || model === "planeintersections" || model === "valleystops" || model === "pitchmeetings" || model === "valleyrelease" || model === "valleylayouts") && query.has("fresh");
      const index: Record<string, { region: string; sha: string; screen?: boolean; extra?: boolean; unseen?: boolean; tile?: string }> =
        JSON.parse(await readFile(fresh ? path.join(comparison, "fresh-index.json") : path.join(report, "photo-index.json"), "utf8"));
      const entry = index[id];
      if (!entry || query.get("sha") !== entry.sha)
        return new Response("Photograph is outside this validation set", { status: 404 });
      const archive = model === "layeredpitches" ? "side-pitches" : trials.get(model ?? "") ?? "valley-layouts";
      const batch = (model === "layeredpitches" || model === "sidepitches") && entry.unseen && entry.tile && /^\d{4}-\d{4}$/.test(entry.tile) ? path.join("fresh", entry.tile) :
        model === "jointpitches" && entry.tile && /^\d{4}-\d{4}$/.test(entry.tile) ? path.join("crossing", entry.tile) : model === "jointpitches" && entry.extra ? "extension" : model === "branchplanes" && entry.extra ? "next" : (model === "shadowplanes" || model === "planeintersections") && entry.extra ? "confirmation" :
        model === "pitchmeetings" && entry.extra ? "remaining" :
        model !== "valleyrelease" || entry.screen ? "fresh" : entry.extra ? "confirmation" : "check";
      const root = fresh ? path.join(process.cwd(), ".run", archive, batch) : surveyRoot;
      const folder = entry.region === "Mooroolbark" ? vicmapRoot : path.join(root, entry.region);
      const file = id.startsWith("edit-")
        ? path.join(process.cwd(), "data/roof-surface-images", entry.sha.slice(0, 2), entry.sha + ".png")
        : path.join(folder, id + ".png");
      const image = await readFile(file);
      if (createHash("sha256").update(image).digest("hex") !== entry.sha)
        return new Response("The archived photograph has changed", { status: 409 });
      return new Response(new Uint8Array(image), { headers: {
        "Content-Type": "image/png", "Cache-Control": "private, max-age=31536000, immutable",
      } });
    }
    if (query.has("cases")) {
      const data = await readFile(path.join(comparison, "cases.jsonl.gz"));
      return new Response(new Uint8Array(data), { headers: {
        "Content-Type": "application/x-ndjson", "Content-Encoding": "gzip", "Cache-Control": "private, no-store",
      } });
    }
    if (query.has("register")) {
      return new Response(await readFile(path.join(comparison, "roof-register.csv"), "utf8"), { headers: {
        "Content-Type": "text/csv; charset=utf-8", "Content-Disposition": 'attachment; filename="roof-register.csv"',
      } });
    }
    const html = await readFile(path.join(report, "review.html"), "utf8");
    return new Response(html, { headers: {
      "Content-Type": "text/html; charset=utf-8", "Cache-Control": "private, no-store",
      "Content-Security-Policy": `default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self'${model === "shadoweaves" || model === "layeredpitches" ? " data:" : ""}; base-uri 'none'; form-action 'none'; frame-ancestors 'self'`,
      "X-Content-Type-Options": "nosniff",
    } });
  } catch {
    return new Response("The archived validation files are unavailable", { status: 404 });
  }
}
