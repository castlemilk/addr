import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { ABOVE } from "@/lib/scan/ladder";
import { measures,quarters,rate,squares,total } from "@/lib/scan/squares";
import { number,portion } from "@/lib/suburbs/format";
import { Share } from "../suburbs/Figures";
import styles from "./front.module.css";

/** Census shares for Mooroolbark, from the installed snapshot. */
export type Homes={houses:number|null;mortgage:number|null;outright:number|null;rented:number|null};
const read=measures.trees,groups=quarters(),[few,most]=[rate(groups[0],"trees"),rate(groups[groups.length-1],"trees")];
/** "Most homes", but "more than half of homes". */
const ofHomes=(share:number)=>{const words=portion(share).toLowerCase();return words+(/^(most|nearly all)$/.test(words) ? " homes" : " of homes");};
const left=Math.min(...squares.map(s=>s.x)),top=Math.min(...squares.map(s=>s.y));
const wide=Math.max(...squares.map(s=>s.x))-left+1,high=Math.max(...squares.map(s=>s.y))-top+1;

/** Why to read the suburb first, told with the one suburb that has a full scan. The Census lines need the snapshot. */
export default function ReadSuburb({homes}:{homes?:Homes}) {
  return <section id="read" className={styles.read} aria-labelledby="read-title"><div>
    <div><h2 id="read-title">Read a suburb before you fall for a house</h2>
      <p>{homes?.houses!=null && homes.mortgage!=null && <>In Mooroolbark, {ofHomes(homes.houses)} are separate houses, and {portion(homes.mortgage).toLowerCase()} are still being paid off. </>}
        addr’s scan of Mooroolbark marked {number(total(squares,"trees"))} trees. The squares with the most roofs have {number(most,1)} trees for each roof, against {number(few,1)} where homes are few.</p>
      {homes && <Share label="How homes are held in Mooroolbark" rest="other or not stated" parts={[["with a mortgage",homes.mortgage],["owned outright",homes.outright],["rented",homes.rented]]}/>}
      <p className={styles.go}><Link href="/suburbs/vic/mooroolbark" prefetch={false}>Read Mooroolbark</Link>
        <Link href={ABOVE} prefetch={false}>See all {squares.length} squares <ArrowRight size={17} aria-hidden/></Link></p>
      <small>addr scan, September 2026, mostly not yet checked by a person.{homes && " Homes: 2021 Census."}</small></div>
    <figure><svg viewBox={"0 0 "+wide+" "+high} role="img" aria-label="Mooroolbark in squares. A bigger square has more trees for each roof.">
      {squares.map((s,i)=>{
        const value=read.read(s),size=value==null ? .14 : .2+.74*Math.min(1,Math.sqrt(value/read.top));
        return <rect key={i} x={(s.x-left+.5-size/2).toFixed(2)} y={(s.y-top+.5-size/2).toFixed(2)} width={size.toFixed(2)} height={size.toFixed(2)}/>;
      })}</svg><figcaption>A bigger square has more trees for each roof</figcaption></figure>
  </div></section>;
}
