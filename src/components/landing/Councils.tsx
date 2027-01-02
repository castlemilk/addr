import Link from "next/link";
import { ArrowRight,ChartNoAxesColumn,Columns3 } from "lucide-react";
import { lenses } from "@/lib/council/lenses";
import { COMPARE,COUNCILS,TOGETHER } from "@/lib/council/links";
import styles from "./front.module.css";

const words=["none","one","two","three","four"];

/** The two things to do with a council, and what each lens asks. */
export default function Councils() {
  return <section id="councils" className={styles.councils} aria-labelledby="councils-title"><div>
    <h2 id="councils-title">For councils</h2>
    <p>Analyse yours, or set it beside {words[TOGETHER-1]} others.</p>
    <div className={styles.two}>
      <Link href={COUNCILS} prefetch={false}><ChartNoAxesColumn size={26} aria-hidden/><span><strong>Analyse my council</strong><small>What stands out, then every suburb through {lenses.length} lenses.</small></span><ArrowRight size={20} aria-hidden/></Link>
      <Link href={COMPARE} prefetch={false}><Columns3 size={26} aria-hidden/><span><strong>Compare my council</strong><small>The same lens over each council, side by side.</small></span><ArrowRight size={20} aria-hidden/></Link>
    </div>
    <ul aria-label="What the lenses ask">{lenses.map(lens=><li key={lens.id}><strong>{lens.name}</strong>{lens.question}</li>)}</ul>
  </div></section>;
}
