// Renders a home beside its street. The street and every figure are made up and stay in this file.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const show=await page("src/components/beside/Beside.tsx");
const id=n=>"00000000-0000-4000-8000-"+String(n).padStart(12,"0");
const lot=(n,areaM2,extra={})=>({uuid:id(n),id:n,name:n+" EXAMPLE STREET, FILLTOWN VIC 3999",number:String(n),street:"EXAMPLE STREET",parcel:"p"+n,areaM2,
  gradePercent:n/2,canopyPercent:null,builtPercent:20,frontageM:n===3 ? null : 15,peerUuid:null,...extra});
const release={version:"a".repeat(64)},suburb={salCode:"29998",name:"Filltown",slug:"filltown",state:"VIC",postcodes:["3999"]};
const list=[lot(9,700),lot(3,900),lot(5,650),lot(7,640),lot(1,600),lot(11,610),lot(13,620,{parcel:"p11"})];
const read=results=>url=>url.includes("/valuation") ? {evidence:{suburb,release}} :
  url.includes("street=") ? {results,page:{total:results.length}} : /suburbs\/\d+\/properties/.test(url) ? {selected:results.find(a=>a.uuid===id(3)) ?? null} :
  {address:{...lot(3),lat:-37,lon:145}};

const full=show({uuid:id(3)},read(list));
assert(full.includes("3 Example Street beside Example Street"));
assert(/<h1[^>]*>3 Example Street</.test(full) && /aria-current="page"[^>]*>Street</.test(full),"The same top as its report, with Street open");
assert(full.includes("The biggest of 6 measured lots"),"The home’s place is said in words, and a shared lot counts once");
assert(full.includes("6 lots") && full.indexOf(">1 Example Street<")<full.indexOf(">11 Example Street<"),"Lots stand in street order");
assert(full.includes("Not available"),"A measure this home doesn’t have reads as a gap");
assert(!full.includes("Its square") && !full.includes("Twelve homes"),"Scan views stay with the scanned suburb");
assert(show({uuid:id(3)},read([lot(3,900),lot(5,650)])).includes("needs its own reading, and 5 measured lots"),"Two lots are too few to call anything unusual");
assert(show({uuid:id(3)},read([lot(3,900)])).includes("No neighbours to compare yet"));
const long=url=>url.includes("street=") ? {results:list.filter(a=>a.uuid!==id(3)),page:{total:260}} : read(list)(url);
assert(show({uuid:id(3)},long).includes("The biggest of 6 measured lots"),"A home past the first 200 on a long road is still in its own comparison");
assert(show({uuid:id(3)},read([lot(5,650)])).includes("doesn’t hold this address"),"An address outside the register says so");
console.log("A home beside its street: places, order, shared lots and gaps read correctly");
