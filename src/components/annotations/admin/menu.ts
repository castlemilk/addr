import { ArrowLeftRight, CalendarCheck, CircleHelp, Cpu, Download, Flag, Gauge, GraduationCap, House, Images, ListChecks, Ruler, Users, type LucideIcon } from "lucide-react";
import type { AdminView } from "../../../lib/annotations/admin-views";

/** A page of Fieldwork, or a workbench page of the addr it runs in. */
export type Entry = { label: string; Icon: LucideIcon } & ({ view: AdminView } | { space: "queues" | "scenes" | "processing" | "training"; href: string });
export type Group = { title?: string; entries: Entry[] };

const MENU: Group[] = [
  { entries: [{ view: "today", label: "Today", Icon: CalendarCheck }] },
  { title: "Check", entries: [{ view: "readings", label: "Readings", Icon: Ruler }, { view: "photos", label: "Photos", Icon: Images },
    { view: "corrections", label: "Corrections", Icon: ArrowLeftRight }] },
  { title: "Workspace", entries: [{ view: "people", label: "People", Icon: Users }, { view: "exports", label: "Exports and connections", Icon: Download }] },
];
/** Scans, roofs and training live on the computer that runs addr. Fieldwork on its own never lists them. */
const RUNNING: Group = { title: "addr", entries: [{ view: "addr", label: "Where addr stands", Icon: Gauge },
  { space: "queues", label: "Review queues", href: "/queues", Icon: ListChecks }, { space: "scenes", label: "Scene review", href: "/scenes", Icon: House },
  { space: "processing", label: "Processing", href: "/scenes/processing", Icon: Cpu }, { view: "gaps", label: "Data gaps", Icon: CircleHelp },
  { space: "training", label: "Training", href: "/scenes/training", Icon: GraduationCap }] };

const REPORTS: Entry = { view: "reports", label: "Reported posts", Icon: Flag };

/** One menu for Fieldwork and the workbench. `inside` is true when Fieldwork opens in addr. `reports` is true only in a
 *  tab opened from the reports service's own link. It hides a name, not the page: the service does the refusing. */
export const adminMenu = (inside: boolean, reports = false): Group[] => inside ?
  [...MENU.slice(0, 2), reports ? { ...RUNNING, entries: [...RUNNING.entries, REPORTS] } : RUNNING, ...MENU.slice(2)] : MENU;
