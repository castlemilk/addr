import { ArrowUpRight } from "lucide-react";
import styles from "./Company.module.css";

/** Who makes addr, at the end of both footers. Set in type: Beneb's own mark stays on its own site. */
export default function Company() {
  return <a className={styles.company} href="https://beneb.systems" target="_blank" rel="noreferrer">
    <span>A <b>Beneb</b> company</span><i aria-hidden="true"><ArrowUpRight size={18} strokeWidth={2.25}/></i>
  </a>;
}
