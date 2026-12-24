import Link from "next/link";
import { daylightFonts } from "@/lib/daylight-fonts";
import { AddrMark } from "../shell/AddrMark";
import Company from "../shell/Company";
import { footer } from "./links";
import styles from "./Footer.module.css";

/** The public footer. The street picture in the local one traces two real blocks, so it stays there. */
export default function Footer() {
  return <footer className={styles.footer+" "+daylightFonts}>
    <div className={styles.columns}>
      <div><Link className={styles.brand} href="/" aria-label="addr home"><AddrMark size={34}/>addr</Link>
        <p>Get to know a suburb before you move.</p></div>
      {footer.map(([name,links])=><nav key={name} aria-label={name}><strong>{name}</strong>
        {links.map(([label,href])=><Link key={href} href={href} prefetch={false}>{label}</Link>)}</nav>)}
    </div>
    <div className={styles.end}><p>Coverage varies by place. A gap means addr has no record, not that there’s nothing there.</p><Company/></div>
  </footer>;
}
