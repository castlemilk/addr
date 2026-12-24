import artwork from "../community/artwork.json";

// The whole public site. Anything that isn't named here is refused, including pages, routes and files added later.
//
// A page also needs a `.public.tsx` or `.public.ts` file beside it, because a public build only compiles those
// (next.config.ts). scripts/test-public-mode.mjs checks that both lists agree.

const place="[a-z0-9]+(?:-[a-z0-9]+)*";
const sal="[1-8]\\d{4}";
const exact=(path:string)=>new RegExp("^"+path+"$");

export const publicPages={
  "/":exact("/"),
  "/suburbs":exact("/suburbs"),
  "/suburbs/[state]":exact("/suburbs/[a-zA-Z]{2,3}"),
  "/suburbs/[state]/[slug]":exact("/suburbs/[a-zA-Z]{2,3}/"+place),
  "/news":exact("/news"),
  "/privacy":exact("/privacy"),
  "/terms":exact("/terms"),
  "/credits":exact("/credits"),
  "/brief":exact("/brief"),
  "/brief/weekly":exact("/brief/weekly"),
};

export const publicData={
  "/api/brief":exact("/api/brief"),
  "/api/updates":exact("/api/updates"),
  "/api/suburbs/map":exact("/api/suburbs/map"),
  /** For the host. It says whether this copy works, and nothing else. */
  "/health":exact("/health"),
};

/** Reads the Go service answers. It has the same list, in internal/property/public.go. */
export const publicProperty={
  "/api/v1/suburbs":exact("/api/v1/suburbs"),
  "/api/v1/suburbs/:sal":exact("/api/v1/suburbs/"+sal),
  "/api/v1/suburbs/:sal/boundary":exact("/api/v1/suburbs/"+sal+"/boundary"),
  "/api/v1/compare/suburbs":exact("/api/v1/compare/suburbs"),
};

/** Files in `public/`. The aerial, the property cutaway and the scenario drawings belong to held pages. */
export const publicFiles=[
  "/favicon.ico",
  "/icon.svg",
  "/addr/community/neighbourhood.webp",
  "/addr/spots/*",
  "/addr/community/landscapes/*",
];
const file=(pattern:string)=>exact(pattern.replaceAll(".","\\.").replace("*","[A-Za-z0-9-]+\\.webp"));
const files=publicFiles.map(file);
// Next names these itself. The build holds only public code, so there is nothing else to find here.
const built=/^\/_next\/static\/[A-Za-z0-9_~%()[\]./-]+$/;
const print=file("/addr/community/landscapes/*");

const allowed=[publicPages,publicData,publicProperty].flatMap(group=>Object.values(group));

/** The image resizer fetches whatever it is asked to, so its target is checked like any other address. */
function image(query:URLSearchParams) {
  const urls=query.getAll("url");
  if (urls.length!==1) return false;
  const [url]=urls;
  if (url.startsWith(artwork.origin+"/")) return print.test(url.slice(artwork.origin.length));
  return files.some(path=>path.test(url)) || (built.test(url) && !url.includes(".."));
}

/** Reads only. Nothing on the public site changes anything, so every other method is refused. */
export function isPublic(method:string,pathname:string,query=new URLSearchParams()) {
  if (method!=="GET" && method!=="HEAD") return false;
  if (pathname==="/_next/image") return image(query);
  if (built.test(pathname)) return !pathname.includes("..") && !/%(?:2e|2f|5c)/i.test(pathname);
  return allowed.some(path=>path.test(pathname)) || files.some(path=>path.test(pathname));
}
