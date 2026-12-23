"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ChevronDown, Layers3 } from "lucide-react";
import { AddrMark } from "./AddrMark";
import { useEffect, useRef, useState, type MouseEvent } from "react";
import "./shell.css";

export type Workspace = "map" | "scenes" | "queues" | "processing" | "training";

/** The five workspaces, in nav order. Labels are sentence case and name the job, not the system. */
export const WORKSPACES: ReadonlyArray<{ key: Workspace; label: string; href: string }> = [
  { key: "map", label: "Map", href: "/map" },
  { key: "scenes", label: "Scene review", href: "/scenes" },
  { key: "queues", label: "Review queues", href: "/queues" },
  { key: "processing", label: "Processing", href: "/scenes/processing" },
  { key: "training", label: "Training", href: "/scenes/training" },
];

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
  /** "page" reads the public palette, for a tool that has moved to Daylight. */
  tone?: "dark" | "light" | "page";
  mobileMenu?: boolean;
  /** Override the workspace derived from the pathname. */
  current?: Workspace;
};

export function WorkbenchNav({ hrefs = {}, onNavigate, tone = "dark", current, mobileMenu }: WorkbenchNavProps) {
  const pathname = usePathname();
  const active = current ?? workspaceForPath(pathname);
  const [expanded, setExpanded] = useState(false);
  const bar = useRef<HTMLDivElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!expanded) return;
    const close = (event: PointerEvent) => {
      if (!bar.current?.contains(event.target as Node)) setExpanded(false);
    };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [expanded]);

  return (
    <div className={tone === "page" ? "workbench-bar workbench-bar-page" : "workbench-bar"} ref={bar}
      onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setExpanded(false); }}
      onKeyDown={event => {
        if (expanded && event.key === "Escape") {
          setExpanded(false);
          toggle.current?.focus();
        }
      }}>
      <Link className="workbench-wordmark" href="/" onClick={onNavigate} aria-label="addr home">{tone === "page" ? <AddrMark size={26} /> : <Layers3 size={21} aria-hidden="true" />}addr</Link>
      {(mobileMenu || active === "map") && <button type="button" className="workbench-switch" aria-label="Switch workspace"
        aria-expanded={expanded} onClick={() => setExpanded(value => !value)} ref={toggle}>
        <span>{WORKSPACES.find(space => space.key === active)?.label}</span><ChevronDown size={15} aria-hidden="true" />
      </button>}
      <nav aria-label="Workspaces" className={`workbench-nav workbench-nav-${tone}`}>
        {WORKSPACES.map(workspace => (
          <Link
            key={workspace.key}
            className="workbench-link"
            href={hrefs[workspace.key] ?? workspace.href}
            aria-current={active === workspace.key ? "page" : undefined}
            onClick={expanded ? event => { setExpanded(false); onNavigate?.(event); } : onNavigate}
          >
            {workspace.label}
          </Link>
        ))}
      </nav>
    </div>
  );
}
