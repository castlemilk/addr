import Link from "next/link";
import { ArrowRight,Landmark,MessageCircle,Ruler,UserCheck,type LucideIcon } from "lucide-react";
import { designLink,SAMPLE_ADDRESS } from "@/lib/explorer/street";
import styles from "./front.module.css";

const kinds:[LucideIcon,string,string][]=[
  [Landmark,"Public record","Land, zones, the Census"],[Ruler,"addr’s estimate","Roofs, trees, slope, shade"],
  [MessageCircle,"Someone said it","Neighbours and their posts"],[UserCheck,"Checked by a person","Corrected outlines and site visits"],
];
const next=[["Find a block that fits","Search measured sites in Mooroolbark by slope, trees, land, water and planning.","/explore?view=sites","Find sites"],
  ["Try a change before you pay for one","Put an extension or a tree on a block. See its shadow, its runoff and the distance to every fence.",designLink(SAMPLE_ADDRESS),"Try an extension"],
  ["Compare what you’ve saved","Homes, suburbs and searches side by side, with the gaps left showing.","/reports","Open saved"]] as const;

/** Where figures come from, said once in plain words, with a way to watch it happen. */
export default function Knows() {
  return <section id="knows" className={styles.knows} aria-labelledby="knows-title">
    <div className={styles.how}>
      <div><h2 id="knows-title">addr tells you when it doesn’t know</h2>
        <p>A record, an estimate, someone’s word and a person’s check each get their own line. A gap gets a reason, never a zero.</p>
        <Link href="/measured" prefetch={false}>Watch one roof get measured <ArrowRight size={17} aria-hidden/></Link>
        <Link href="/suburbs/vic/mooroolbark/scan" prefetch={false}>See how sure the scan is <ArrowRight size={17} aria-hidden/></Link></div>
      <dl>{kinds.map(([Icon,name,text])=><div key={name}><dt><Icon size={20} aria-hidden/>{name}</dt><dd>{text}</dd></div>)}
        <div data-gap><dt>Not available</dt><dd>The year most houses were built</dd></div></dl>
    </div>
    <div className={styles.trio}>{next.map(([title,text,href,label])=><article key={title}><h3>{title}</h3><p>{text}</p><Link href={href} prefetch={false}>{label} <ArrowRight size={17} aria-hidden/></Link></article>)}</div>
  </section>;
}
