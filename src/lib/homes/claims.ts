import type { Listing,Reading,SunHours } from "./types";
import { sunHours } from "./types";

export type Verdict="agrees"|"partly"|"differs"|"unknown";
export type ClaimCheck={claim:string;verdict:Verdict;finding:string;from:string};
export const verdicts:Record<Verdict,string>={agrees:"addr’s reading agrees",partly:"Partly",differs:"addr’s reading differs",unknown:"addr can’t tell"};

const n=(value:number,places=0)=>value.toLocaleString("en-AU",{maximumFractionDigits:places});
const hour=(h:number)=>(h%12||12)+(h<12 ? " am" : " pm");
type Facts=Reading & {canopy:number|null;sun?:SunHours};
type Topic=[RegExp,(facts:Facts,said:string)=>Omit<ClaimCheck,"claim">];

const missing=(what:string)=>({verdict:"unknown" as const,finding:"addr has no "+what+" for this home.",from:"No reading"});
const topics:Topic[]=[
  [/\b(?:sun[- ]?(?:filled|drenched|lit|soaked|kissed)|sunny)\b[^.!?;,]*\b(?:garden|yard|backyard|courtyard|lawn|grounds?|outdoors?|entertaining)\b/i,({sun})=>{
    if (!sun) return missing("sun reading");
    const best=Math.max(...sun.winter),at=sunHours[sun.winter.indexOf(best)],summer=Math.max(...sun.summer);
    return {verdict:best>=60 ? "agrees" : best>=30 ? "partly" : "differs",from:"addr’s sun model, 15 January and 15 July. Trees counted, cloud left out",
      finding:"In July, "+n(best)+"% of the open ground is in sun at the best hour, "+hour(at)+". In January it’s "+n(summer)+"%. That’s the whole block, not one part of it."};
  }],
  [/\b(?:flat|level|near[- ]level)\s+(?:block|land|allotment|site|lot|parcel)\b/i,({slope})=>slope==null ? missing("slope") : {
    verdict:slope<=3 ? "agrees" : slope<=8 ? "partly" : "differs",from:"Mapped ground heights",
    finding:"The ground falls "+n(slope,1)+" m in every 100 m across the block."}],
  [/\b(?:flood[- ]free|no flood(?:ing)?(?: (?:risk|overlay|zone))?|never flood(?:s|ed)|above (?:the )?flood)\b/i,({floodPercent})=>floodPercent==null ? missing("flood planning map") :
    floodPercent>0 ? {verdict:"differs",from:"Vicmap Planning",finding:n(floodPercent,1)+"% of the block is under a flood planning control. Ask the council what that means here."} :
    {verdict:"unknown",from:"Vicmap Planning",finding:"No flood planning control covers the block. That can’t show it won’t flood, so ask the council and your insurer."}],
  [/\b(?:leafy (?:block|garden|yard|backyard|surrounds)|established (?:trees|gardens?)|mature trees|shady (?:garden|yard|backyard))\b/i,({canopy})=>canopy==null ? missing("tree scan") : {
    verdict:canopy>=15 ? "agrees" : canopy>=5 ? "partly" : "differs",from:"addr’s tree scan",
    finding:"Tree crowns cover about "+n(canopy)+"% of the block in the photo addr read."}],
];

/** Each thing the ad says that addr can measure, beside what addr has. Everything else stays the ad's word. */
export function checkClaims(home:Pick<Listing,"text"|"landM2">,facts:Facts):ClaimCheck[] {
  const checks:ClaimCheck[]=[];
  if (home.landM2!=null) {
    const {lotM2,sharedBy}=facts,gap=lotM2 ? Math.abs(home.landM2-lotM2)/lotM2*100 : 0;
    checks.push({claim:n(home.landM2)+" m² of land",...(lotM2==null ? missing("measured land area") :
      sharedBy ? {verdict:"unknown" as const,from:"Mapped property outline",
        finding:"The mapped outline is "+n(lotM2)+" m², and "+sharedBy+" addresses share it. The title says how much of it goes with this home."} : {
      verdict:gap<=2 ? "agrees" as const : gap<=5 ? "partly" as const : "differs" as const,from:"Mapped property outline",
      finding:"The mapped outline is "+n(lotM2)+" m²."+(gap>2 ? " Check the title for the size that counts." : "")})});
  }
  for (const [pattern,read] of topics) {
    const said=pattern.exec(home.text)?.[0].replace(/\s+/g," ").trim();
    if (said) checks.push({claim:said,...read(facts,said)});
  }
  return checks;
}
