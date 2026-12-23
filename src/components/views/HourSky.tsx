import type { Light } from "@/lib/sun";
import styles from "./sky.module.css";

/** An hour as a small sky, with the sun as high as it stands. For the stops of a `Track`. */
export default function HourSky({light,altitude}:{light:Light;altitude:number}) {
  const y=46-Math.max(-14,altitude)*.5;
  return <span className={styles.stop}><svg viewBox="0 0 64 64" className={styles.hour} data-light={light}>
    <rect x="1" y="1" width="62" height="62" rx="13" className={styles.sky}/>
    {altitude>-3 ? <circle cx="32" cy={y.toFixed(1)} r="8" className={styles.sun}/> : <path d="M37 18a10 10 0 1 0 8 15 8 8 0 0 1-8-15Z" className={styles.moon}/>}
    <path d="M0 50h64a14 14 0 0 1-14 14H14A14 14 0 0 1 0 50Z" className={styles.land}/></svg></span>;
}
