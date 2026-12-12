import Image from "next/image";
import { Eye, EyeOff } from "lucide-react";
import { useState } from "react";
import styles from "./platform.module.css";

// Illustrative overlays registered to the fictional aerial in public/addr.
// They are independent of the address register and never enter an annotation.
const house = "M478 329 1131 325 1144 540 961 542 964 595 832 596 832 625 661 625 661 596 478 597Z";
const site = "M290 57 1225 57 1234 831 290 831Z";
const greenery = "M296 63 945 63 945 307 892 324 476 328 475 615 661 621 688 635 686 814 301 814 303 429 389 429 382 318 304 317Z M733 640 1001 625 1011 815 730 815Z";

function Overlay({ layer }: { layer: string }) {
  switch (layer) {
    case "roofs":
      return <>
        <path d={house} stroke="#a9ffff" fill="#06bfd544" />
        <path d="M478 329 620 431 814 431 895 325 900 536 814 431M620 431 478 596M900 536 964 595M900 536 1011 406 1030 406 1144 540M895 325 1011 406M1030 406 1131 325M661 625 766 566 784 566 832 625" stroke="white" strokeWidth={4} fill="none" />
        <path d="M658 451H831V545H658Z" fill="#ffbc144d" stroke="#ffe081"/>
      </>;
    case "buildings":
      return <>
        <path d={site} stroke="white" strokeDasharray="16 10" fill="none"/>
        <path d={house + "M313 320H381V397H313Z M1157 395 1220 395 1223 454 1165 452Z"} fill="#ffb84755" stroke="#ffd173"/>
      </>;
    case "trees":
      return <g stroke="#b9fbb4" fill="#34bd5b66">
        <path d="M350 -30Q270 95 334 219T513 234Q661 218 761 216T796 -30Z"/>
        <ellipse cx="889" cy="743" rx="123" ry="80"/>
        <ellipse cx="488" cy="737" rx="75" ry="70"/>
        <ellipse cx="375" cy="502" rx="66" ry="73"/>
      </g>;
    case "landscape":
      return <>
        <path d={greenery} fill="#69de6566" stroke="#acf3a9"/>
        <path d="M998 139H1143L1150 255H1000Z" fill="#11cbed99" stroke="#c2f4ff" />
        <path d="M1003 546H1103L1115 850H1015Z M687 621H726V854H687Z" fill="#f7d39066" stroke="#fff0d0"/>
      </>;
    case "shadow":
      return <path d="M429 300 577 236 710 165 802 208 814 260 747 317 650 342 605 369 478 349ZM763 775 970 728 1056 818 970 877 943 933 815 910 752 858Z" fill="#2f205fa6" stroke="#e8daff" strokeDasharray="14 10"/>;
    case "flood":
      return <>
        <path d={site} stroke="white" strokeDasharray="16 10" fill="none"/>
        <path d="M-10 396Q120 452 289 659T677 757Q839 725 991 806T1257 738T1550 693V1030H-10Z" fill="#0271de8f" stroke="#8ce1ff"/>
      </>;
  }
}

type PreviewLayer = { id: string; legend: string };

export default function LayerPreview({ layer, comparison }: { layer: PreviewLayer; comparison?: PreviewLayer }) {
  const [visible, setVisible] = useState(true);
  return <figure className={styles.preview}>
    <Image alt="Illustrative aerial view of a suburban property with solar panels and a pool"
      src="/addr/aerial.webp" width={1536} height={1024} sizes="(max-width: 860px) 94vw, 54vw" />
    {(visible || comparison) && <svg aria-hidden viewBox="0 0 1536 1024" strokeWidth="6" strokeLinejoin="round">
      {comparison && <g data-overlay={comparison.id}><Overlay layer={comparison.id} /></g>}
      {visible && <g data-overlay={layer.id}><Overlay layer={layer.id} /></g>}
    </svg>}
    <button type="button" onClick={() => setVisible(value => !value)} aria-pressed={visible} aria-label="Show example overlay">
      {visible ? <EyeOff size={16}/> : <Eye size={16}/>}{visible ? "Hide layer" : "Show layer"}
    </button>
    <figcaption aria-live="polite">{[visible && layer.legend, comparison?.legend].filter(Boolean).join(" + ") || "Illustrative aerial"}</figcaption>
  </figure>;
}
