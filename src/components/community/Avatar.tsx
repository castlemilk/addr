import type { CSSProperties, ReactNode } from "react";
import { accessories, animals, skies, voices, type Member, type Voice } from "@/lib/community/model";

export function Portrait({persona,size=38}:{persona:Voice;size?:number}) {
  const {portrait,name}=voices[persona];
  return <span className="co-portrait" role="img" aria-label={name+" persona"} data-voice={persona}
    style={{"--face":size+"px",backgroundPosition:(portrait%3)*50+"% "+(portrait<3 ? 0 : 100)+"%"} as CSSProperties}/>;
}

export function Handle({member}:{member:Member}) {
  return member.persona ? <>
    <span className="co-author">{voices[member.persona].name}</span>
    <span className="co-operator">Persona by @{member.name}</span>
  </> : <span className="co-author">@{member.name}</span>;
}

// Leaf, sky and neckwear are paired so every animal remains legible at 32px.
export const colours=[
  ["#a8e1c6","#62bda0","#16594f"], ["#ffce9d","#f09a6e","#ae3b29"],
  ["#aadafa","#6eace2","#184e80"], ["#d4c2f7","#ae8ae3","#62418b"],
  ["#ffe089","#f8b43a","#186a64"], ["#ffc0ce","#f2849c","#a33250"],
  ["#77d9df","#29a7b7","#225880"], ["#37497b","#24375e","#d44c33"],
];

function signature(name:string) {
  let value=2166136261;
  for (const c of name.toLowerCase()) value=Math.imul(value^c.charCodeAt(0),16777619);
  return value>>>0;
}

const ink="#1e292f";
const cream="#fff4dc";
const pair=(element:ReactNode)=><>{element}<g transform="translate(100 0) scale(-1 1)">{element}</g></>;

function Eyes({look,big=false}:{look:number;big?:boolean}) {
  return <>{[33,67].map(x=><g key={x} transform={"translate("+x+" 51)"}>
    <ellipse rx={big ? 6.1 : 4.5} ry={big ? 6.8 : 5.4} fill={ink}/>
    <circle r="1.75" cx={-1.1+look} cy="-2.05" fill="white"/>
    <circle r=".8" cx="1.3" cy="2.6" fill="#fcf7e4" opacity=".8"/>
  </g>)}</>;
}

function Cheeks({colour="#f68b79"}:{colour?:string}) {
  return pair(<g><ellipse cx="24" cy="62" rx="6" ry="3.3" fill={colour} opacity=".76"/>
    <path d="M22 60.6l-1 2.2m5-2.2-1 2.2" fill="none" stroke="#fff1dc" strokeWidth="1.3" opacity=".8"/></g>);
}

function Shoulders({fur,chest}:{fur:string;chest:string}) {
  return <>
    <path fill={fur} d="M10 107Q14 69 50 69T90 107"/>
    <path fill={chest} d="M29 103Q31 77 50 77T71 103"/>
  </>;
}

function Koala() {
  return <>
    <Shoulders fur="#687e91" chest={cream}/>
    {pair(<g>
      <path fill="#60798c" d="M31 19C14 8 0 22 1 38L-1 43L4 42L2 49L9 47Q23 61 37 44Z"/>
      <circle fill="#8ca3b2" cx="20" cy="32" r="19"/>
      <circle cx="20" cy="33" r="13.4" fill={cream}/>
      <circle cx="21" cy="35" r="9" fill="#edb49d"/>
      <path d="M8 30l2-8 5 1-2-2 7-2" fill="none" stroke="#bac8d0" strokeWidth="2.5"/>
    </g>)}
    <path fill="#728a9d" d="M14 56Q15 21 50 21Q85 21 86 56L89 64L85 63Q82 84 50 84Q18 84 15 63L11 64Z"/>
    <path fill="#92a9b8" d="M15 56Q19 21 50 21Q81 21 85 56Q75 75 50 75T15 56"/>
    <path fill="#d2d9d9" d="M14 57Q21 61 34 57Q50 53 66 57Q79 61 86 57Q81 79 50 79T14 57"/>
    <ellipse fill={cream} cx="50" cy="68" rx="18" ry="11"/>
    <path d="m40 26 5-7 1 5 8-7-1 6 8-3-2 7" fill="#92a9b8"/>
    <path fill={ink} d="M40 62C40 56 43 45 50 45S60 56 60 62Q60 68 50 68T40 62"/>
    <ellipse cx="47" cy="52" rx="3" ry="2" transform="rotate(-30 47 52)" fill="#586776"/>
    <path d="M46 71Q50 75 54 71" stroke={ink} strokeWidth="1.8" fill="none"/>
    <Cheeks/>
  </>;
}

function BushAnimal({kind}:{kind:"Kangaroo"|"Wombat"|"Possum"}) {
  const roo=kind==="Kangaroo", possum=kind==="Possum";
  const [fur,shadow,light]=roo ? ["#d98547","#a95331","#f7bc7c"] :
    possum ? ["#8d8594","#514e65","#c0b5bd"] : ["#b47c54","#754933","#dcad7f"];
  return <>
    <Shoulders fur={shadow} chest={light}/>
    {pair(roo ? <g>
      <path fill={shadow} d="M26 43C18 36 14 9 23 0Q38 7 37 35Z"/>
      <path fill={fur} d="M24 36Q14 17 23 0Q37 14 37 32Z"/>
      <path fill="#ffb696" d="M28 37Q21 19 23 7Q31 15 33 33Z"/>
    </g> : !possum ? <g>
      <circle cx="21" cy="32" r="13" fill={shadow}/>
      <circle cx="21" cy="31" r="12" fill={fur}/>
      <circle cx="21" cy="31" r="8" fill="#774534"/>
      <path fill="#d28e78" d="M14 32Q20 25 27 31L20 38Z"/>
    </g> : <g transform="translate(-4 -3)">
      <path fill={shadow} d="M14 42Q3 11 18 14Q33 16 36 34Z"/>
      <path fill={fur} d="M14 40Q7 13 18 14Q32 17 36 34Z"/>
      <path fill="#eba18a" d="M18 35Q13 17 19 20Q26 23 29 32Z"/>
    </g>)}
    {roo ? <>
      <path fill={shadow} d="M20 51Q19 27 50 26Q81 27 80 51Q80 73 63 78Q50 91 37 78Q20 73 20 51"/>
      <path fill={fur} d="M20 51Q19 27 50 26Q81 27 80 51Q78 68 60 75H40Q22 68 20 51"/>
    </> : <>
      <path fill={shadow} d="M8 61C9 28 34 21 50 21S91 28 92 61Q91 85 50 86Q9 85 8 61"/>
      <path fill={fur} d="M8 61C9 28 34 21 50 21S91 28 92 61Q84 78 50 78T8 61"/>
    </>}
    {possum ? <>
      {pair(<path d="M12 55C22 32 39 31 50 54Q30 71 12 55" fill={shadow}/>)}
      <path fill={cream} d="M50 34Q57 40 57 51L64 59L50 70L36 59L43 51Q43 40 50 34"/>
    </> : pair(<path fill={light} d="M23 44Q26 34 38 38L37 41Q29 39 23 44"/>)}
    <path fill={light} d={roo ? "M20 56Q37 65 42 50Q50 43 58 50Q63 65 80 56Q74 79 50 79T20 56" :
      "M9 58Q29 62 41 52Q50 47 59 52Q71 62 91 58Q85 81 50 81T9 58"}/>
    <ellipse fill={cream} cx="50" cy="68" rx={roo ? 15 : 20} ry="13"/>
    <path fill="none" d="M50 63v6Q44 76 40 70M50 69Q56 76 60 70" stroke={ink} strokeWidth="1.9"/>
    <path fill={possum ? "#cd675f" : ink} d={possum ? "M43 60Q50 55 57 60Q56 65 50 67Q44 65 43 60" :
      "M38 59Q39 52 50 52T62 59Q59 67 50 67T38 59"}/>
    <ellipse fill="white" opacity=".45" cx="47" cy={possum ? 60 : 56} rx="3" ry="1.4"/>
    {possum ? pair(<path fill="none" strokeWidth="1.4" stroke={ink} d="m33 65-16-1m16 5-15 3"/>) : <Cheeks/>}
    <path fill={fur} transform={roo ? "translate(0 6)" : ""} d="M40 24l-3-5 10 3 4-6 3 6 9-3-2 7"/>
  </>;
}

function Platypus() {
  return <>
    <Shoulders fur="#72503e" chest="#e8bd81"/>
    <path fill="#755041" d="M10 59Q10 19 50 19Q90 19 90 59Q90 83 50 83T10 59"/>
    <path fill="#a66b48" d="M11 60C11 26 37 19 50 19S89 26 89 60Q74 72 50 72T11 60"/>
    {pair(<path fill="#efca92" d="M17 53Q19 38 33 42Q39 43 42 51L39 59Q19 62 17 53"/>)}
    <path fill="#993f25" d="M24 68Q32 58 50 56T76 68Q78 84 50 84T24 68"/>
    <path fill="#f59d36" d="M22 68Q26 63 35 61L41 54Q50 51 59 54L65 61Q74 63 78 68Q78 77 50 77T22 68"/>
    <path fill="#ffcd69" d="M25 67Q31 62 36 62L41 54Q50 51 59 54L64 62Q69 62 75 67Q50 63 25 67"/>
    {pair(<ellipse cx="44" cy="60" rx="1.9" ry="1.4" fill="#854526"/>)}
    <path fill="#a66b48" d="M39 23l-4-8 11 5 8-6-1 7 11-3-2 7"/>
    <Cheeks/>
  </>;
}

function Bird({kind}:{kind:"Galah"|"Cockatoo"|"Fairy-wren"}) {
  const blue=kind==="Fairy-wren", white=kind==="Cockatoo";
  const fur=blue ? "#398bdb" : white ? "#fffbed" : "#f28c9f";
  const shade=blue ? "#1e4887" : white ? "#d7e0e0" : "#d65b7d";
  const crest=blue ? "#64c7ed" : white ? "#ffd543" : "#fce4dc";
  return <>
    <Shoulders fur={blue ? ink : white ? "#b6c6cf" : "#7a8292"} chest={fur}/>
    <path fill={shade} d="M16 54C16 28 34 20 50 20S84 28 84 54V67Q77 87 50 88T16 67Z"/>
    <path fill={fur} d="M16 53C16 27 34 19 50 19S84 27 84 53L85 63L80 61L81 69Q64 82 50 82T19 69L20 61L15 63Z"/>
    {white ? <>
      <path fill="#e5a518" d="M36 23Q34 6 66 5Q58 8 54 15Q67 9 79 14Q68 16 60 26Z"/>
      <path fill={crest} d="M35 24Q30 5 63 4Q49 10 48 17Q56 11 73 13Q57 16 53 25Z"/>
      <path fill={fur} d="M22 37Q29 17 52 19Q68 21 76 33Z"/>
    </> : <path fill={crest} d="M22 36Q22 22 34 20Q26 14 22 16Q30 8 47 15Q56 4 69 9Q61 11 57 17Q73 15 80 26Q71 22 68 25Q56 34 48 33L50 29Q34 42 22 36"/>}
    {blue ? <>
      <path fill={ink} d="M15 41Q32 38 50 48Q68 38 85 41Q84 59 79 63L69 62Q65 75 50 77T31 62L21 63Q16 59 15 41"/>
      {pair(<circle cx="33" cy="51" r="7" fill="#8acdf2"/>)}
    </> : <Cheeks colour={white ? "#ffcb43" : "#d64768"}/>}
    <path fill={blue || white ? ink : "#8c534b"} d="M39 59Q50 50 61 59Q58 70 50 72Q42 70 39 59"/>
    <path fill={blue ? "#3f526d" : white ? "#526071" : "#ffe1b0"} d="M39 58Q50 46 61 58L50 65Z"/>
    <path fill="none" stroke={crest} strokeWidth="2" d="m39 78 3 2 2-2m9 1 3 2 2-2"/>
  </>;
}

function Accessory({style,accent}:{style:number;accent:string}) {
  if (style===1 || style===2) return <>
    <path d="M20 49l-5-2m30 3q5-4 10 0m25-1 5-2" fill="none" stroke={ink} strokeWidth="3.1"/>
    {pair(<g>
      {style===1 ? <circle fill="#f0feff" fillOpacity=".09" cx="33" cy="51" r="11.8" stroke={ink} strokeWidth="3"/> :
        <path fill={ink} d="M18 43Q32 40 47 44L45 55Q42 65 30 62Q18 61 18 43"/>}
      <path d="m25 49 3-4m1 4 3-4" stroke="white" strokeWidth="2" opacity=".68"/>
    </g>)}
  </>;
  if (style===3) return <>
    <path fill={accent} d="M59 88L73 80L86 102H65Z"/>
    <path stroke={cream} strokeWidth="3" d="m66 99 11-6"/>
    <path fill={accent} d="M18 76Q49 88 82 76L81 88Q50 101 19 88Z"/>
    <path stroke={cream} strokeWidth="2.3" d="m28 81 1 10m6-9 1 10m30-10-1 10m7-12-1 10"/>
  </>;
  if (style===4) return <>
    {pair(<path fill={accent} d="M50 88Q29 70 30 86T38 96Z"/>)}
    {pair(<path fill="white" opacity=".38" d="M37 84L47 88L37 89Z"/>)}
    <circle cx="50" cy="88" r="5.4" fill={accent} stroke={cream} strokeWidth="1.4"/>
  </>;
  return null;
}

export default function Avatar({member,size=36}:{member:Member;size?:number}) {
  if (member.persona) return <Portrait persona={member.persona} size={size}/>;
  const {animal,sky,accessory}=member.avatar;
  const kind=animals[animal];
  const [paper,shade,accent]=colours[sky];
  const seed=signature(member.name);
  const bird=kind==="Fairy-wren" || kind==="Galah" || kind==="Cockatoo";
  return <svg viewBox="0 0 100 100" width={size} height={size} role="img"
    aria-label={kind+" on "+skies[sky]+(accessory ? ", "+accessories[accessory].toLowerCase() : "")}
    style={{borderRadius:"50%",display:"block",overflow:"hidden"}}
    strokeLinejoin="round" strokeLinecap="round" data-avatar={member.name}>
    <rect width="100" height="100" fill={paper}/>
    <path fill={shade} d="M0 60Q28 79 100 53V100H0Z"/>
    {Array.from({length:8},(_,i)=>{
      const n=seed>>>(4*i);
      return <circle key={i} cx={8+i*12} cy={(n&15)+4} r={1+(n%4)*.52}
        fill={(n&4) ? "#fff" : shade} opacity={.75}/>;
    })}
    <g transform={"rotate("+((seed%9)-4)+" 50 60)"}>
      {kind==="Koala" ? <Koala/> : kind==="Platypus" ? <Platypus/> : bird ? <Bird kind={kind}/> : <BushAnimal kind={kind}/>}
      <Eyes look={(seed%5-2)*.43} big={kind==="Possum"}/>
      <Accessory style={accessory} accent={accent}/>
    </g>
  </svg>;
}
