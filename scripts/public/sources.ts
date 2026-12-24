/**
 * The news and data sources the public site may show, each with terms that allow it. The rest are held: Council News
 * Wire's relays, City of Melbourne permits (they name addresses), the cash rate (outside the RBA's open licence), and
 * publishers whose terms are unclear or don't allow reuse. Read a source's terms before you add it.
 * Consumer Affairs Victoria's news list is held too, because most of it is about people and businesses it has acted
 * against. For what any other source says about one, see people.ts.
 */
const open=new Set([
  "abs","rba","nsw-government","nsw","qld-government","vic-consumer-law","vic-rents","sro","federal-register",
  // Links to projects on council and state pages, chosen and described by addr.
  "yarra-ranges-notices","vic-planning","yarra-projects","yarra-roads","maroondah-projects","knox-projects","melbourne-projects",
  "maroondah-works","manningham-works","whitehorse-works","school-projects-vic","knox-planning","melbourne-works","sydney-works","nsw-transport-projects",
]);

/** `abs-` is one source for each ABS series. */
export const publicSource=(id:string)=>open.has(id) || /^abs-[a-z-]+$/i.test(id);
