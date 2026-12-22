import { readFile } from "node:fs/promises";
import path from "node:path";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { NearbySurveyMarks, SurveyMark } from "../gen/property/v1/evidence_pb";
import { verifiedLayer } from "./design/local-layer";
import { ELEVATION_NOTE, type Centre } from "./elevation";
import { horizontalMetres } from "./geodesy";
import { elevationSamples } from "./elevation-store";

export type SurveyMarks = PlainMessage<NearbySurveyMarks>;
export type Mark = PlainMessage<SurveyMark>;
type Control = Omit<Mark,"distanceM"|"terrainAhdM"|"heightClass">;
// SMES uses separate horizontal and vertical classifications. Neither a
// GDA2020 adjustment nor a height technique establishes an adjusted height.
const classes:Record<string,string>={ASCT:"level-adjusted",SCT:"levelled",SST:"estimated"};
type Archive = {
  schema:number;
  bounds:number[];
  pages:{fetched:string; sha256:string; count:number}[];
  marks:Control[];
};

const directory=path.join("data","observations","mooroolbark","position");
const source="https://discover.data.vic.gov.au/dataset/vicmap-position-survey-control-mark-point";
const radiusM=250;
const note="Selected OK marks with published AHD heights and adjusted GDA2020 positions within 250 m of the pin. The 0.1 m uncertainty limit is horizontal. Height class comes from the SMES symbol. Marks may be above or below ground. Offsets are shown as published and never applied.";
const fields=new Set(["ufi","markId","name","number","lat","lon","eastingM","northingM","positionDate",
  "horizontalUncertaintyM","smesSymbol","heightAhdM","heightTechnique","heightOrder","heightSource","heightDate",
  "verticalUncertaintyM","groundToMarkM"]);

const read=verifiedLayer(bytes=>{
  const {schema,bounds,pages,marks}=JSON.parse(bytes.toString("utf8")) as Archive;
  if ((schema!==1 && schema!==2) || bounds.length!==4 || !bounds.every(Number.isFinite) || !pages.length || !marks.length ||
      pages.some(p=>!Number.isInteger(p.count) || p.count<=0 || !Number.isFinite(Date.parse(p.fetched)) ||
      !/^[0-9a-f]{64}$/.test(p.sha256)) || pages.reduce((n,p)=>n+p.count,0)<marks.length) {
    throw Error("Incomplete Vicmap Position snapshot");
  }
  const [w,s,e,n]=bounds;
  const ids=new Set<number>();
  for (const m of marks) {
    if ((schema===2 ? typeof m.smesSymbol!=="string" || !Object.hasOwn(classes,m.smesSymbol) : m.smesSymbol!==undefined) ||
        Object.keys(m).some(k=>!fields.has(k)) || !Number.isSafeInteger(m.ufi) || m.ufi<=0 || ids.has(m.ufi) ||
        !Number.isSafeInteger(m.markId) || m.markId<=0 || !/^\d{9}$/.test(m.number) ||
        ![m.name,m.number,m.heightTechnique,m.positionDate].every(v=>typeof v==="string" && v) ||
        ![m.lat,m.lon,m.eastingM,m.northingM,m.heightAhdM,m.horizontalUncertaintyM].every(Number.isFinite) ||
        !(m.lon>=w-.0001 && m.lon<=e+.0001 && m.lat>=s-.0001 && m.lat<=n+.0001) ||
        !(m.horizontalUncertaintyM>0 && m.horizontalUncertaintyM<=.1) ||
        ![m.verticalUncertaintyM,m.groundToMarkM].every(v=>v===undefined || Number.isFinite(v)) ||
        ![m.heightDate,m.heightOrder,m.heightSource].every(v=>v===undefined || typeof v==="string")) {
      throw Error("Invalid survey mark");
    }
    ids.add(m.ufi);
  }
  return {marks,bounds,fetched:pages[0].fetched};
});

function distance(a:Centre,b:Centre) {
  return horizontalMetres([a.lon,a.lat],[b.lon,b.lat]);
}

export async function surveyMarksAt(pin:Centre,version?:string,folder=directory):Promise<SurveyMarks|undefined> {
  try {
    const hash=(await readFile(path.join(folder,"marks.sha256"),"utf8")).trim();
    if (!/^[0-9a-f]{64}$/.test(hash)) return;
    const snapshot=await read(path.join(folder,"marks.json"),hash);
    if (!snapshot) return;
    const [w,s,e,n]=snapshot.bounds;
    if (!(pin.lon>=w && pin.lon<=e && pin.lat>=s && pin.lat<=n)) return;
    // Do not claim an empty or complete result near the cut edge. The WFS
    // geometry used to select a page can differ from its adjusted coordinates.
    const margin=radiusM+15;
    if ([e,w].some(lon=>distance(pin,{lat:pin.lat,lon})<margin) ||
        [s,n].some(lat=>distance(pin,{lon:pin.lon,lat})<margin)) return;
    const marks:Mark[]=[];
    for (const m of snapshot.marks) {
      const metres=distance(pin,m);
      if (metres<=radiusM) marks.push({
        ...m,...(m.smesSymbol && {heightClass:classes[m.smesSymbol]}),distanceM:Number(metres.toFixed(2)),
      });
    }
    marks.sort((a,b)=>a.distanceM-b.distanceM || a.ufi-b.ufi);
    const ground=elevationSamples(marks.map(m=>[m.lon,m.lat]),version);
    ground?.heights.forEach((z,i)=>{
      if (z!=null) marks[i].terrainAhdM=Number(z.toFixed(2));
    });
    const terrain=marks.some(m=>m.terrainAhdM!=null);
    return {
      version:hash.slice(0,24), fetched:snapshot.fetched, source, radiusM, marks,
      note:terrain ? note+" Ground at the mark is independent of lot profile coverage. "+ELEVATION_NOTE : note,
      credit:(terrain ? "Vicmap Position and Vicmap Elevation" : "Vicmap Position")+
        " © State of Victoria, Department of Transport and Planning. Selected and reprojected by addr.",
      licence:"https://creativecommons.org/licenses/by/4.0/",
      terrainVersion:ground?.version,
    };
  } catch {
    // An optional control file must never take down the address or terrain.
    return;
  }
}
