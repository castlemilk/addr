/** Fieldwork's pages. Each has its own address, so a link or a reload returns to it. */
export const ADMIN_VIEWS = ["today", "readings", "photos", "corrections", "people", "exports", "addr", "gaps", "reports"] as const;
export type AdminView = typeof ADMIN_VIEWS[number];

/** Pages about addr itself. They read the computer addr runs on, so Fieldwork on its own has none. */
export const RUNNING_VIEWS: readonly AdminView[] = ["addr", "gaps", "reports"];
const GAPS = ["quality", "suburbs", "benchmark"];

/** The page a query string asks for. Older links keep their meaning: ?properties opens Readings, and a
 *  queue link (?project=&item=&q=&tag=) opens Photos. Nothing at all opens Today. */
export function adminView(search: string): AdminView {
  const params = new URLSearchParams(search);
  if (params.has("properties")) return GAPS.some(key => params.get(key) === "1") ? "gaps" : "readings";
  const view = params.get("view");
  if ((ADMIN_VIEWS as readonly (string | null)[]).includes(view)) return view as AdminView;
  return ["project", "item", "q", "tag"].some(key => params.get(key)) ? "photos" : "today";
}
/** Relative, because Fieldwork opens at /annotations in addr and at / on its own. */
export const adminHref = (view: AdminView) => view === "readings" ? "?properties=1" : view === "gaps" ? "?properties=1&quality=1" : "?view=" + view;
