import Link from "next/link";
import { ArrowRight,CloudRain,House,Images,Mountain,ScanSearch,Scale,Sun,TreePine } from "lucide-react";
import { historyLink } from "@/lib/history/links";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import styles from "./front.module.css";

const part=(id:string)=>"/reports/"+SAMPLE_ADDRESS.uuid+"#"+id;
// Each answer sits on the property report, beside its source. No reading is repeated here.
const questions=[
  {icon:Sun,ask:"Does the roof get enough sun?",answer:"Hours of direct sun on every roof face, in winter and summer.",href:part("roof")},
  {icon:CloudRain,ask:"How much rain lands on it?",answer:"Move the rain and see how much each face catches.",href:part("rain")},
  {icon:Mountain,ask:"How steep is the block?",answer:"The ground as one line across the lot, with its height at any point.",href:part("ground")},
  {icon:TreePine,ask:"How much shade is there?",answer:"Tree cover, crowns that reach over the fence, and the nature strip.",href:part("trees")},
  {icon:Scale,ask:"What rules apply here?",answer:"Zones, planning controls and who runs the services.",href:part("services")},
  {icon:House,ask:"What’s it worth?",answer:"A range when there are sales addr may use. When there aren’t, it says so.",href:part("value")},
  {icon:ScanSearch,ask:"Is it bigger than its neighbours?",answer:"Land, slope and tree cover beside the middle site nearby.",href:part("benchmarks")},
  {icon:Images,ask:"What has changed?",answer:"Two dated aerial photos of the same lot, one over the other.",href:historyLink(SAMPLE_ADDRESS)},
];

export default function Questions() {
  return <section id="questions" className={styles.questions} aria-labelledby="questions-title">
    <h2 id="questions-title">Ask one address anything</h2>
    <p>These open the report for 27 Cambridge Road, a real house in Mooroolbark. Search for your own to get the same answers, wherever addr has the records.</p>
    <ul>{questions.map(({icon:Icon,ask,answer,href})=><li key={ask}><Link href={href} prefetch={false}>
      <Icon size={24} aria-hidden/><strong>{ask}</strong><span>{answer}</span><ArrowRight size={18} aria-hidden/></Link></li>)}</ul>
  </section>;
}
