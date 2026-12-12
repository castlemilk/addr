import Link from "next/link";
import { ArrowUpRight, Sun, Waves, Wind } from "lucide-react";
import { examples,scenarioLink } from "@/lib/scenarios/types";
import styles from "./scenarios.module.css";

export const modes={
  flood:{name:"Flood",Icon:Waves},heat:{name:"Heat",Icon:Sun},wind:{name:"Wind",Icon:Wind},
};

export default function ScenarioExamples({landing=false}:{landing?:boolean}) {
  return <div className={landing ? styles.landing : styles.examples}>
    <h2 id="scenario-examples">{landing ? "What changes with the weather?" : "Explore more sites"}</h2>
    {landing && <p>Try three Mooroolbark properties. Move the water level, follow a shadow or turn the wind to see how the land and trees shape each site.</p>}
    <div className={styles.cards}>
      {examples.map(example=>{
        const {scenario,title,detail,label}=example;
        const {Icon,name}=modes[scenario];
        return <Link key={scenario} href={scenarioLink(example,scenario)} data-example={scenario} className={styles.card}>
          <div aria-hidden className={styles.preview} style={{backgroundImage:"url(/addr/scenarios/"+scenario+".svg)"}}>
            <span><Icon size={17}/>{name}</span><ArrowUpRight size={21}/>
          </div>
          <div><h3>{title}</h3><p>{detail}</p><span>{label} <ArrowUpRight size={15}/></span></div>
        </Link>;
      })}
    </div>
    <small>Illustrative scenarios from mapped and estimated features. Vicmap © State of Victoria (DTP), CC BY 4.0.</small>
  </div>;
}
