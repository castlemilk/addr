import { load } from "cheerio/slim";
import { strFromU8, unzipSync } from "fflate";
import { snapshot, words } from "../../src/lib/suburbs/database";
import { australian, check, day, link, type Input } from "./normalize";

export const rentCatalogue="https://discover.data.vic.gov.au/dataset/rental-report-quarterly-quarterly-median-rents-by-lga";
const agency="https://www.dffh.vic.gov.au";
const quarters=["March","June","September","December"];
const sheetName="All properties";

// Read just the four workbook parts needed for the statewide table. Never
// extract files to disk, evaluate formulae or follow links embedded in Excel.
function workbook(bytes:Uint8Array) {
  function part(name:string) {
    let found=false;
    const file=unzipSync(bytes,{filter:entry=>{
      if (entry.name!==name) return false;
      check(!found && entry.originalSize>0 && entry.originalSize<=2*1024*1024,"Unexpected rental workbook part");
      found=true;
      return true;
    }})[name];
    check(file,"Missing rental worksheet");
    const xml=strFromU8(file);
    check(!/<!DOCTYPE|<!ENTITY/i.test(xml),"Unexpected XML in rental report");
    return load(xml,{xml:true});
  }
  const book=part("xl/workbook.xml");
  const id=book('sheet[name="All properties"]').attr("r:id");
  check(id && /^rId\d+$/.test(id),"Missing All properties sheet");
  const relations=part("xl/_rels/workbook.xml.rels");
  const sheet=relations('Relationship[Id="'+id+'"]').attr("Target");
  check(sheet && /^worksheets\/sheet\d+\.xml$/.test(sheet),"Unknown rental worksheet");
  const shared=part("xl/sharedStrings.xml");
  const labels=shared("si").toArray().map(n=>shared(n).text().trim());
  const $=part("xl/"+sheet);
  const rows=$("sheetData > row");
  check(rows.length<=200,"Unexpected rental worksheet layout");
  return rows.toArray().map(row=>{
    const cells=new Map<string,string>();
    for (const c of $(row).children("c").toArray()) {
      const key=$(c).attr("r")?.match(/^[A-Z]+/)?.[0];
      const raw=$(c).children("v").text();
      if (key && raw) cells.set(key,$(c).attr("t")==="s"?labels[Number(raw)]:raw);
    }
    return {cells,row:$(row).attr("r")};
  });
}

function rents(bytes:Uint8Array,url:string,updatedOn:string,quarter:number,year:number) {
  const [heading,dates,fields,...rows]=workbook(bytes);
  check(heading?.cells.get("A")==="Quarterly median rents by Local Government Area" &&
    dates?.cells.get("A")===sheetName && fields,"Unknown rental table");
  function columns(q:number,y:number) {
    const label=quarters[q].slice(0,3)+" "+y;
    const keys=[...dates.cells].filter(([,value])=>value===label).map(([k])=>k);
    check(keys.length===2 && fields.cells.get(keys[0])==="Count" && fields.cells.get(keys[1])==="Median",
      "Rental catalogue and worksheet periods disagree");
    return {count:keys[0],median:keys[1],period:y+"-Q"+(q+1),label:quarters[q]+" quarter of "+y};
  }
  const latest=columns(quarter,year);
  const before=columns((quarter+3)%4,quarter===0?year-1:year);
  const councils=new Map<string,{code:string;name:string}>();
  for (const c of snapshot().db.prepare(`SELECT code,json_extract(info,'$.displayName') AS name FROM council
      WHERE json_extract(info,'$.stateCode')='VIC' AND json_extract(info,'$.kind')='council'`).all()) {
    councils.set(words(String(c.name)),{code:String(c.code),name:String(c.name)});
  }
  const items:Input[]=[];
  let skipped=0;
  for (const {cells,row} of rows) {
    const name=cells.get("B");
    if (!name || ["Group Total","Victoria","Metro","Non-Metro"].includes(name)) continue;
    const key=words(name==="Mornington Penin'a"?"Mornington Peninsula":name);
    const council=councils.get(key);
    check(council && row && /^\d+$/.test(row),"Unknown or repeated Victorian council");
    councils.delete(key);
    // A dash is suppressed or unavailable. It is neither $0 nor a reason to
    // fall back to an older quarter and present it as the current one.
    const current=cells.get(latest.median),previous=cells.get(before.median);
    if (current==="-") {skipped++;continue;}
    const count=cells.get(latest.count);
    check(current && /^[1-9]\d*$/.test(current) && count && /^[1-9]\d*$/.test(count) &&
      previous && (previous==="-" || /^[1-9]\d*$/.test(previous)),"Unexpected rent or count");
    const place="LGA:"+council.code;
    const cell=latest.median+row;
    const file=new URL(url);
    file.hash="'"+sheetName+"'!"+cell;
    const prior=previous==="-" ? "" : " The median in the "+before.label+" was $"+previous+".";
    items.push({id:place+"/"+latest.period,places:[place],url:file.href,updatedOn,
      reference:"XLSX · "+sheetName+" · "+cell,
      title:"Median weekly rent in "+council.name+" council area was $"+current+" in the "+latest.label,
      summary:"Homes Victoria counted "+Number(count).toLocaleString("en-AU")+" new lettings across all property types."+prior,
      observation:{measure:"weeklyRent",value:Number(current),period:latest.period,
        previous:previous==="-"?undefined:{value:Number(previous),period:before.period}}});
  }
  check(items.length && !councils.size,"Incomplete Victorian rental table");
  return {items,skipped};
}

export function rentRelease(html:string,today=australian.format(new Date())) {
  const $=load(html);
  const latest=$("li.resource-item").first();
  const date=/^(\d\d)\/(\d\d)\/(\d{4})$/.exec($('td[property="dct:updated"]').text().trim());
  const match=/Median Rents by LGA (Mar|Jun|Sep|Dec) (\d{4})$/i.exec(latest.find(".resource-summary").text().trim());
  check(date && match,"Missing quarterly rental report");
  const quarter=quarters.findIndex(q=>q.startsWith(match[1]));
  const year=Number(match[2]);
  const updatedOn=day([date[3],date[2],date[1]].join("-"));
  check(quarter>=0 && updatedOn<=today && new Date(Date.UTC(year,3*(quarter+1),0)).toISOString().slice(0,10)<=updatedOn,
    "Unexpected rental report date");
  const url=link(latest.find('a[href^="https://www.dffh.vic.gov.au/"]').attr("href"));
  const path=agency+"/quarterly-median-rents-local-government-area-"+quarters[quarter].toLowerCase()+"-quarter-"+year;
  check(url===path || url===path+"-excel","Unexpected rental report link");
  return {url,redirect:(location:string)=>{
    const target=new URL(link(location));
    check(target.origin===agency && /^\/sites\/default\/files\/documents\/\d{6}\/[^/]+\.xlsx$/i.test(target.pathname) &&
      !target.search && !target.hash,"Unexpected rental report destination");
    return target.href;
  },read:(bytes:Uint8Array)=>rents(bytes,url,updatedOn,quarter,year)};
}
