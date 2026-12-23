"use client";
import { useEffect, useRef, useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Map as MapIcon, Menu, X } from "lucide-react";
import { AddrMark } from "./AddrMark";
import { workspaceForPath, type WorkbenchNavProps } from "./WorkbenchNav";
import { adminHref } from "@/lib/annotations/admin-views";
import { adminMenu } from "@/components/annotations/admin/menu";
import "./shell.css";

/**
 * The menu around every workbench page, and the page's own actions. It is Fieldwork's menu, so running addr
 * and checking its data are one place: a rail beside the page, or a Menu button on a narrow screen.
 * There is deliberately no title row: the object of work (address, scene, suburb) stays the page's only h1.
 */
export function WorkbenchHeader({ actions, children, hrefs = {}, onNavigate, current }: WorkbenchNavProps & { actions?: ReactNode; children?: ReactNode }) {
  const pathname = usePathname();
  const active = current ?? workspaceForPath(pathname);
  const [expanded, setExpanded] = useState(false);
  const side = useRef<HTMLDivElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!expanded) return;
    const close = (event: PointerEvent) => { if (!side.current?.contains(event.target as Node)) setExpanded(false); };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [expanded]);
  const groups = adminMenu(true);
  const here = groups.flatMap(group => group.entries).find(entry => "space" in entry && entry.space === active)?.label ?? "Menu";
  const follow: WorkbenchNavProps["onNavigate"] = event => { setExpanded(false); onNavigate?.(event); };
  return (
    <header className="review-header workbench-header" data-bare={!actions && !children ? "" : undefined}>
      <div className="workbench-side" ref={side}
        onBlur={event => { if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setExpanded(false); }}
        onKeyDown={event => { if (expanded && event.key === "Escape") { setExpanded(false); toggle.current?.focus(); } }}>
        <Link className="workbench-wordmark" href="/" onClick={onNavigate} aria-label="addr home"><AddrMark size={26} /><span>addr</span></Link>
        <button type="button" className="workbench-toggle" aria-label="Switch workspace" aria-expanded={expanded} ref={toggle} onClick={() => setExpanded(value => !value)}>
          {expanded ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}<span>{here}</span></button>
        <nav aria-label="Workspaces" className="workbench-menu" data-open={expanded || undefined}>
          {groups.map((group, index) => <div key={index}>{group.title && <h2>{group.title}</h2>}
            {group.entries.map(entry => {
              const { label, Icon } = entry, face = <><Icon size={18} aria-hidden="true" /><span>{label}</span></>;
              // Fieldwork reads its page from the address when it loads, so its pages open with a full load.
              return "view" in entry ? <a key={entry.view} href={"/annotations" + adminHref(entry.view)} title={label} onClick={follow}>{face}</a> :
                <Link key={entry.space} href={hrefs[entry.space] ?? entry.href} title={label} aria-current={active === entry.space ? "page" : undefined} onClick={follow}>{face}</Link>;
            })}</div>)}
          <Link className="workbench-map" href={hrefs.map ?? "/map"} title="Open the map" onClick={follow}><MapIcon size={18} aria-hidden="true" /><span>Open the map</span></Link>
        </nav>
      </div>
      {children}
      {actions ? <div className="review-header-actions">{actions}</div> : null}
    </header>
  );
}
