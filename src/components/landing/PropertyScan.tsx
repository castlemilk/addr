import Image from "next/image";
import { ArrowDownRight, ChevronsLeftRight } from "lucide-react";
import { useId, useState, type CSSProperties } from "react";
import styles from "./platform.module.css";

const callouts = [
  { id: "trees", label: "Tree canopy", line: "M295 188 174 101H35", x: 295, y: 188 },
  { id: "roofs", label: "Solar array", line: "M872 376 1058 206H1310", x: 872, y: 376 },
  { id: "buildings", label: "Building footprint", line: "M493 677 352 828H60", x: 493, y: 677 },
] as const;

type Callout = (typeof callouts)[number]["id"];

// Hand-drawn layers in the illustration's pixel frame. The comparison never
// samples a user's imagery or requires the mapping or WebGL bundles.
export function SurveyDrawing() {
  const key = useId();
  const hatch = `url(#${key}-hatch)`;
  const mesh = `url(#${key}-mesh)`;
  return <svg aria-hidden viewBox="0 0 1448 1086" className={styles.survey}
    stroke="#c3b8f5" strokeWidth="2.5" strokeLinejoin="round" fill="none">
    <defs>
      <pattern id={key + "-hatch"} width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(36)">
        <path d="M0 0V14" stroke="#8f8bc9" strokeWidth="2" opacity=".54" />
      </pattern>
      <pattern id={key + "-mesh"} width="39" height="24" patternTransform="matrix(1 -.085 .66 1 775 338)" patternUnits="userSpaceOnUse">
        <path d="M0 0H39V24" strokeWidth="2" stroke="#8f8bc9" opacity=".75" />
      </pattern>
    </defs>
    <path d="M28 416 898 352 1406 714 1436 767 455 988 430 938Z" fill="#2b2868" fillOpacity=".6"/>
    <path d="M28 416 430 938 455 988 1436 767 1431 857 448 1083 28 491Z" fill="#131130" />
    <path d="M28 416 430 938 455 988 1436 767 1431 857 448 1083 28 491Z" fill={hatch} opacity=".54"/>
    <path d="M430 938 1408 735 1436 767M455 988 448 1083M1200 501 1406 664 1408 735" />
    <path d="M820 632Q838 740 1024 814L954 830Q952 800 841 747T776 640M1029 628 1168 788 1368 744 1187 601" fill={hatch}/>
    <path d="M284 380V493L437 690 1199 603V443L592 395Z" fill="#272357" />
    <path d="M284 380V493L437 690V500M512 520 670 508 669 620 512 635ZM556 516V631M625 511V624M746 497V624L807 617V491M880 486V598L974 586V475M921 484V593M1029 490V624L1177 608V474Z" />
    <path d="M1029 490V624L1177 608V474Z" fill={hatch} />
    <path d="M247 342 673 231 719 240 1236 444 744 492 595 408 428 514Z" fill="#3d3a72"/>
    <path d="M247 342 673 231 719 240 1236 444 744 492 595 408 428 514Z" fill={mesh} />
    <path d="M247 342 673 231 719 240 1236 444 744 492 595 408 428 514ZM595 408 719 240M595 408 495 360 673 231" stroke="#ffd21f" strokeWidth="5"/>
    <path d="M773 340 932 328 996 405 832 421Z" fill="#1e1b48" stroke="#ffd21f" strokeWidth="4"/>
    <path d="M826 336 887 415M880 332 942 410M800 378 965 365" />
    <path d="M435 688 1199 603 1199 447M284 493 1017 420M877 618V137M145 530V90" strokeDasharray="10 11" opacity=".8"/>
    <g fill="#ffffff" strokeWidth="4">
      {[[247,342], [719,240], [1236,444], [745,492], [595,408], [428,514], [1199,603], [436,690], [773,340], [932,328], [832,421], [996,405]].map(([x,y]) =>
        <circle key={x} cx={x} cy={y} r="7" />)}
    </g>
  </svg>;
}

export default function PropertyScan({ onLayer }: { onLayer: (id: Callout) => void }) {
  const [split, setSplit] = useState(67);
  return <div className={styles.model} style={{ "--split": split + "%" } as CSSProperties}>
    <Image src="/addr/property.webp" width={1448} height={1086} sizes="(max-width: 860px) 84vw, 48vw"
      alt="Illustrated cutaway of an Australian home with a tiled roof, rooftop solar, mature trees and a planted garden" preload />
    <div className={styles.blueprint}>
      <Image src="/addr/property.webp" width={1448} height={1086} sizes="(max-width: 860px) 84vw, 48vw" alt="" loading="eager" />
      <SurveyDrawing />
    </div>
    <div className={styles.splitLine} aria-hidden><ChevronsLeftRight size={20}/></div>
    <input type="range" min={0} max={100} step={1} value={split}
      onChange={e => setSplit(e.currentTarget.valueAsNumber)}
      aria-label="Compare the illustration with the survey drawing"
      aria-valuetext={`${split}% illustration, ${100-split}% survey drawing`} />
    <svg aria-hidden viewBox="0 0 1448 1086" className={styles.leaders}>
      {callouts.map(c => <g key={c.id}>
        <path d={c.line} stroke="white" strokeWidth="6" fill="none" />
        <path d={c.line} stroke="#1c1a45" strokeWidth="2.8" fill="none" />
        <circle cx={c.x} cy={c.y} r="15" fill="#e2583a" stroke="white" strokeWidth="6" />
      </g>)}
    </svg>
    {callouts.map(c => <a key={c.id} className={styles.callout} href="#layers" data-layer={c.id}
      onClick={() => onLayer(c.id)}>{c.label}<ArrowDownRight size={14} aria-hidden /></a>)}
  </div>;
}
