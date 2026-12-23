import RoofLines,{type Spot} from "../views/RoofLines";
import { ring24,roofs,seenLines } from "@/lib/scan/roofs";

export type Home="27"|"24";
export type StepId="photo"|"found"|"outline"|"lines"|"faces"|"checks"|"address"|"person";
export type MeasureStep={id:StepId;label:string;title:string;text:string;source:string};

const folds24=roofs["24"].folds.filter(f=>f.seen!==undefined);
export const shown24=folds24.filter(f=>f.seen!=null).length;
const area=(home:Home)=>roofs[home].faces.reduce((sum,f)=>sum+f.area,0);

export const steps:Record<Home,MeasureStep[]>={
  "27":[
    {id:"photo",label:"Photo",title:"One photo, frozen",text:"67 m across, centred on the house. addr keeps a fingerprint of the file, so nobody can swap the picture under the outlines.",source:"The photo isn’t in this page, which draws only what was found in it"},
    {id:"found",label:"Shapes",title:"60 things found",text:"The model marks everything it can name, neighbours’ too. All of it starts as a guess, and none of it counts as checked.",source:"addr scan, September 2026"},
    {id:"outline",label:"Outline",title:"The edge is straightened",text:"Joining two neighbouring photos gave a better outline. It now matches one saved earlier almost exactly.",source:"Compared in November 2026"},
    {id:"lines",label:"Lines",title:"Real lines in the photo",text:"addr looks for straight lines inside the outline: ridges, hips and valleys.",source:"addr line search"},
    {id:"faces",label:"Faces",title:roofs["27"].faces.length+" faces fitted",text:"Every face leans at "+roofs["27"].faces[0].pitch+"°. Together they cover "+area("27").toFixed(0)+" m² of roof.",source:"Heights are worked out, never measured"},
    {id:"checks",label:"Checks",title:"The faces have to close",text:"No gaps, no overlaps, and water has to run off. Passing means the shape is possible, not that it’s right.",source:"addr shape check"},
    {id:"address",label:"Address",title:"Whose roof is it?",text:"One property has to hold at least 85% of the roof, and no other more than 15%. The nearest address never wins by default.",source:"Vicmap property boundaries"},
    {id:"person",label:"Person",title:"4 of 60 decided",text:"A reviewer agreed with two shapes and sent two back. The other 56 are still guesses.",source:"Saved review, September 2026"},
  ],
  "24":[
    {id:"photo",label:"Photo",title:"One photo, frozen",text:"65 m across, centred on the house. addr keeps a fingerprint of the file, so nobody can swap the picture under the outlines.",source:"The photo isn’t in this page, which draws only what was found in it"},
    {id:"found",label:"Shapes",title:"90 things found",text:"The model marks everything it can name, neighbours’ too. All of it starts as a guess, and none of it counts as checked.",source:"addr scan, September 2026"},
    {id:"outline",label:"Outline",title:"The edge is straightened",text:"A raw outline wobbles with the pixels. Tidying removes the wobble and keeps the corners.",source:"addr outline check"},
    {id:"lines",label:"Lines",title:"Real lines in the photo",text:seenLines.length+" straight lines inside the outline. Tile rows and tree edges are thrown out first.",source:"addr line search"},
    {id:"faces",label:"Faces",title:roofs["24"].faces.length+" faces fitted",text:"The first automatic fit. Every face leans at "+roofs["24"].faces[0].pitch+"°, over "+area("24").toFixed(0)+" m² of roof.",source:"Heights are worked out, never measured"},
    {id:"checks",label:"Checks",title:shown24+" of "+folds24.length+" folds show in the photo",text:"A fold counts as seen when a line in the photo lies within half a metre and 10° of it. The other "+(folds24.length-shown24)+" are addr’s best guess.",source:"Worked out from the lines and faces above"},
    {id:"address",label:"Address",title:"Whose roof is it?",text:"One property has to hold at least 85% of the roof, and no other more than 15%. The nearest address never wins by default.",source:"Vicmap property boundaries"},
    {id:"person",label:"Person",title:"One fix",text:"addr drew a hip where a reviewer saw a valley. The reviewer’s line is 1.8 m long, and addr had covered none of it. With the fix it covers all but 6 cm.",source:"Saved review of 24 Cambridge Road"},
  ],
};

const dash={fill:"none",stroke:"var(--addr-ink)",strokeWidth:2.4,strokeLinecap:"round",strokeLinejoin:"round"} as const;
/** The small picture at each stop. Lines and faces use the home's own roof. */
export function StepPicture({id,home}:{id:StepId;home:Home}) {
  const faces=roofs[home].faces.map(f=>f.ring);
  if (id==="faces") return <RoofLines faces={faces} label=""/>;
  if (id==="lines") return home==="24" ? <RoofLines ring={ring24} seen={seenLines} label=""/> :
    <RoofLines folds={roofs[home].folds.filter(f=>f.kind!=="eave" && f.kind!=="edge")} label=""/>;
  return <svg viewBox="0 0 40 40">{{
    photo:<g {...dash}><rect x="3" y="7" width="34" height="26" rx="4" fill="var(--addr-sky)"/><path d="M4 28l10-9 7 6 6-5 9 8"/></g>,
    found:<g strokeDasharray="3 2.4" stroke="var(--addr-ink)" strokeWidth="1.8"><rect x="4" y="5" width="14" height="12" fill="var(--addr-building)"/><rect x="22" y="4" width="14" height="14" rx="7" fill="#8ec5a1"/>
      <rect x="5" y="22" width="12" height="13" rx="6" fill="#8ec5a1"/><rect x="22" y="23" width="13" height="11" fill="var(--addr-building)"/></g>,
    outline:<g {...dash}><path d="M7 9l5-2 6 2 7-2 8 2-1 7 1 6-1 9-7 1-6-1-6 1-6-2 1-7-1-6z" stroke="var(--addr-roof)" strokeDasharray="3.4 3"/><path d="M7 8L33 8L32 32L7 31Z"/></g>,
    checks:<g {...dash}><path d="M5 34L20 8l15 26z" fill="var(--addr-building)"/><path d="M20 8v26" stroke="var(--addr-leaf)" strokeWidth="3.2"/></g>,
    address:<g {...dash}><path d="M20 36C10 25 7 20 7 15a13 13 0 0126 0c0 5-3 10-13 21z" fill="var(--addr-sun)"/><circle cx="20" cy="15" r="4" fill="var(--addr-ink)"/></g>,
    person:<g {...dash} stroke="var(--addr-leaf)"><circle cx="20" cy="20" r="15"/><path d="M13 20.5l5 5.5 9.5-12" strokeWidth="3.4"/></g>,
  }[id]}</svg>;
}
export const square=(half:number):Spot[]=>[[-half,-half],[half,-half],[half,half],[-half,half]];
