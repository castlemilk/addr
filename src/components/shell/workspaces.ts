import type { MouseEvent } from "react";

export type Workspace = "map" | "scenes" | "queues" | "processing" | "training";

/** Which workspace a route belongs to. Roof review, candidates and training coverage are one workspace. */
export function workspaceForPath(pathname: string | null | undefined): Workspace {
  const path = (pathname || "/").replace(/\/+$/, "") || "/";
  if (path === "/" || path === "/map") return "map";
  if (path.startsWith("/queues")) return "queues";
  if (path.startsWith("/scenes/processing")) return "processing";
  if (path.startsWith("/scenes/training") || path.startsWith("/scenes/candidates") || path.startsWith("/reviews")) return "training";
  if (path.startsWith("/scenes")) return "scenes";
  return "map";
}

export type WorkbenchNavProps = {
  /** Per-workspace href overrides, e.g. a Map link that returns to the captured location. */
  hrefs?: Partial<Record<Workspace, string>>;
  /** Pages with drafts pass their existing guard so leaving is blocked with the page's own message. */
  onNavigate?: (event: MouseEvent<HTMLAnchorElement>) => void;
  /** Override the workspace derived from the pathname. */
  current?: Workspace;
};
