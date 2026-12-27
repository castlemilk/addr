// Homes for sale: a listings file in the format of docs/design/homes-for-sale.md, with drawings in place of photos.
// Every drawing says MOCK, so a picture of a page can't be mistaken for a real ad.
import { rmSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

export const about="homes for sale and their drawings";

const walls=["#c9a48c","#d8d2c4","#8f9ba3","#b7613f","#e4dcc8","#70806f"],roofs=["#6d3b2e","#4b525a","#8a5a3c","#3f4a44","#7a7f86"],skies=["#9cc7e6","#f2c79b","#c6d3da","#b4a7d6"];
const views={
  front:(w,r)=>`<rect y="430" width="960" height="210" fill="#86a868"/><path d="M430 640 470 470h60l60 170z" fill="#b9b4aa"/><rect x="230" y="270" width="500" height="200" fill="${w}"/><path d="M190 280 480 130 770 280z" fill="${r}"/>
    <rect x="450" y="350" width="66" height="120" fill="#4b3a30"/><rect x="280" y="320" width="110" height="80" fill="#dbe9ef"/><rect x="580" y="320" width="110" height="80" fill="#dbe9ef"/><circle cx="850" cy="360" r="86" fill="#4f7347"/><rect x="838" y="420" width="24" height="80" fill="#6b4d35"/>`,
  kitchen:(w,r)=>`<rect width="960" height="640" fill="#efe9dd"/><rect y="470" width="960" height="170" fill="#b98f62"/><rect x="60" y="80" width="840" height="120" fill="${w}"/><rect x="60" y="330" width="840" height="140" fill="${r}"/><rect x="50" y="310" width="860" height="26" fill="#f7f7f4"/><rect x="380" y="205" width="200" height="100" fill="#bcd9e8"/>`,
  bedroom:(w,r)=>`<rect width="960" height="640" fill="${w}"/><rect y="500" width="960" height="140" fill="#9b7a55"/><rect x="250" y="250" width="460" height="110" rx="16" fill="${r}"/><rect x="220" y="350" width="520" height="180" rx="18" fill="#f6f3ec"/><rect x="60" y="100" width="150" height="220" fill="#bcd9e8"/>`,
  garden:(w,r)=>`<rect y="330" width="960" height="310" fill="#7d9f5c"/><rect y="290" width="960" height="60" fill="#9a7b56"/>${[120,300,640,840].map((x,i)=>`<circle cx="${x}" cy="${260-i*9}" r="${70+i*12}" fill="#4f7347"/><rect x="${x-9}" y="300" width="18" height="90" fill="#6b4d35"/>`).join("")}<rect x="380" y="430" width="230" height="110" fill="${r}"/><rect x="395" y="415" width="200" height="20" fill="${w}"/>`,
  plan:(w,r)=>`<rect width="960" height="640" fill="#fbfaf6"/><path d="M160 110h640v420H160zM160 320h300M460 110v420M460 380h340M640 380v150" fill="none" stroke="#33383d" stroke-width="10"/><rect x="180" y="130" width="250" height="160" fill="${w}" opacity=".35"/><rect x="480" y="130" width="300" height="220" fill="${r}" opacity=".25"/>`,
};
const names={front:"the front of the house",kitchen:"the kitchen",bedroom:"a bedroom",garden:"the back garden",plan:"the floor plan"};
const kinds=Object.keys(views);

async function drawings(folder,sharp) {
  const list=[];
  for (let i=0;i<30;i++) {
    const kind=kinds[i%5],wall=walls[i%6],roof=roofs[(i*2)%5],type=["webp","jpg","png","avif"][i%10===9 ? 3 : i%3];
    // Most photos are wide. A tall one and a very wide one show how each frame crops them.
    const [width,height]=i===12 ? [640,960] : i===17 ? [1600,500] : [960,640];
    const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 960 640" preserveAspectRatio="xMidYMid slice"><rect width="960" height="640" fill="${skies[i%4]}"/>${views[kind](wall,roof)}
      <text x="480" y="330" font-family="sans-serif" font-size="110" font-weight="700" text-anchor="middle" fill="#fff" fill-opacity=".82" stroke="#222" stroke-opacity=".35" stroke-width="3">MOCK</text>
      <text x="480" y="384" font-family="sans-serif" font-size="34" text-anchor="middle" fill="#fff" stroke="#222" stroke-opacity=".5" stroke-width="1">drawing ${i+1}, not a real home</text></svg>`;
    const file="mock-"+kind+"-"+String(i+1).padStart(2,"0")+"."+type,image=sharp(Buffer.from(svg));
    await (type==="webp" ? image.webp({quality:70}) : type==="jpg" ? image.jpeg({quality:74}) : type==="avif" ? image.avif({quality:45,effort:0}) : image.png({palette:true})).toFile(path.join(folder,file));
    list.push({file,alt:"Mock drawing of "+names[kind],kind});
  }
  return list;
}

const title=text=>text.toLowerCase().replace(/(?:^|[\s,])[a-z]/g,s=>s.toUpperCase());

export async function build({data,root,world}) {
  const sharp=createRequire(path.join(root,"package.json"))("sharp"),file=data("listings","homes.json");
  rmSync(path.dirname(file),{recursive:true,force:true});
  const shots=await drawings(path.dirname(data("listings","photos","x")),sharp),pictures=(from,count)=>Array.from({length:count},(_,i)=>{const {file,alt}=shots[(from+i)%30];return {file,alt};});
  const {homes,place,dice,daysAgo}=world,roll=dice("homes for sale"),day=n=>daysAgo(n).slice(0,10);
  const agents=[{name:"Mock Realty",link:"https://example.com/mock-realty"},{name:"Pat Example at Placeholder & Partners",link:"https://example.com/placeholder"},{name:"Sample Homes"},
    {name:"The Extremely Long and Entirely Invented Real Estate Agency of the Outer Eastern Suburbs",link:"https://example.com/long"}];
  const at=h=>({street:title((h.unit ? h.unit+"/" : "")+h.number+" "+h.street),suburb:place.name,state:place.state,postcode:place.postcode,property:h.uuid});
  const by=kind=>homes.find(h=>h.kind===kind),example=homes.find(h=>h.id===29790),opens=(...days)=>days.map(([n,from,to])=>({date:day(-n),from,to}));
  const plain=homes.filter(h=>h.kind==="house" && h!==example);
  const long="This is mock wording, written to fill the space that a long ad takes. The home is invented, and so is everything in it. ";

  /** Each of these stands for one state of the page. The id is the end of its address. */
  const special=[
    {id:"mock-example",...at(example),kind:"House, brick veneer",price:"$890,000 to $970,000",low:890000,high:970000,beds:4,baths:2,cars:2,landM2:648,photos:pictures(0,9),agent:agents[0],
      opens:opens([2,"11:00","11:30"],[5,"17:15","17:45"],[9,"15:00","15:30"],[-3,"11:00","11:30"]),
      text:"A made-up family home with a sun-filled backyard on a level block, among established trees.\n\nThe agent calls it flood free. addr checks what it can, and leaves the rest as the seller’s words."},
    {id:"mock-no-price",...at(plain[3]),kind:"House",price:"Contact agent",beds:3,baths:1,cars:1,photos:pictures(5,3),agent:agents[2],text:"The seller hasn’t given a price."},
    {id:"mock-no-photo",...at(plain[9]),kind:"House, needs work",price:"Offers over $612,000",low:612000,beds:2,baths:1,photos:[],agent:agents[1],text:"No photos were supplied."},
    {id:"mock-one-photo",...at(plain[14]),kind:"Townhouse",price:"$745,000",low:745000,high:745000,beds:3,baths:2,cars:1,photos:pictures(10,1),agent:agents[0],opens:opens([3,"08:30","09:00"])},
    {id:"mock-two-photos",...at(plain[19]),kind:"House",price:"$1,050,000 to $1,150,000",low:1050000,high:1150000,beds:5,baths:3,cars:4,photos:pictures(12,2),agent:agents[1],text:"One tall photo, and one that isn’t."},
    {id:"mock-many-photos",...at(plain[27]),kind:"House, two storeys",price:"$1,320,000",low:1320000,beds:5,baths:3,cars:2,photos:pictures(0,30),agent:agents[0],text:"Thirty photos, the most a home can have.",opens:opens(...Array.from({length:8},(_,i)=>[i*2+1,"10:00","10:30"]))},
    {id:"mock-photos-no-words",...at(plain[33]),kind:"House",price:"$860,000",low:860000,beds:3,baths:2,cars:2,photos:pictures(20,6),agent:agents[2]},
    {id:"mock-under-offer",...at(plain[38]),kind:"House",price:"$799,000",low:799000,beds:3,baths:1,cars:2,photos:pictures(3,4),agent:agents[0],status:"under-offer",text:"Sunny courtyard. Under offer."},
    {id:"mock-land",...at(by("empty")),kind:"Vacant land",price:"$480,000",low:480000,landM2:702,photos:pictures(8,1),agent:agents[1],text:"A flat block with nothing on it. The ad’s size isn’t the mapped size."},
    {id:"mock-unit",...at(by("units")),kind:"Unit in a row of twelve",price:"$395,000 to $430,000",low:395000,high:430000,beds:1,baths:1,cars:0,photos:pictures(11,2),agent:agents[2],text:"Shares its pin with eleven others."},
    {id:"mock-no-lot",...at(by("no-lot")),kind:"House",price:"$710,000",low:710000,beds:3,baths:1,photos:pictures(15,3),agent:agents[0],text:"addr has no mapped lot for this address. It says it’s near level land."},
    {id:"mock-unsure-roof",...at(by("unsure")),kind:"House",price:"$830,000",low:830000,beds:4,baths:2,cars:2,photos:pictures(18,3),agent:agents[1],text:"Nobody can read the roof. The garden is a shady garden."},
    {id:"mock-long-address",...at(homes.find(h=>h.kind==="long")),kind:"A long description of a kind of home, for most of the eighty letters it can have",price:"Expressions of interest closing at five on the last Friday of the month, ask us",beds:12,baths:10,cars:20,landM2:648,
      photos:pictures(16,3),agent:agents[3],opens:opens([4,"12:00","12:30"]),text:(long.repeat(12).trim()+"\n\n").repeat(5).trim()},
    {id:"mock-not-in-addr",street:"1 Nowhere Near Here Road",suburb:"Mockton",state:"QLD",postcode:"4999",kind:"House",price:"$540,000",low:540000,beds:3,baths:1,cars:1,photos:pictures(22,2),agent:agents[2],text:"addr has no record of this address, so it adds no readings."},
    {id:"mock-wrong-record",...at(plain[44]),street:"999 "+title(plain[44].street),kind:"House",price:"$655,000",low:655000,beds:3,photos:pictures(24,2),agent:agents[0],text:"This ad names another home’s record, so addr leaves the readings out."},
    {id:"mock-expired",...at(plain[50]),kind:"House",price:"$700,000",low:700000,beds:3,photos:pictures(26,2),agent:agents[0],until:day(1),text:"This one ended yesterday, so nobody should see it."},
    {id:"mock-last-day",...at(plain[51]),kind:"House",price:"$705,000",low:705000,beds:3,baths:2,photos:pictures(27,2),agent:agents[0],until:day(-2),text:"This one ends in two days."},
  ];
  const ads=["Close to the mock station.","A quiet spot with a sun-drenched garden.","Freshly painted, with leafy surrounds.","Flat land and room to move.","","A short walk to made-up shops, and mature trees along the back fence."];
  const taken=new Set(special.map(h=>h.property)),rest=plain.filter(h=>!taken.has(h.uuid));
  const usual=Array.from({length:32},(_,i)=>{
    const low=roll.whole(46,168)*10000,beds=roll.whole(2,5),home=rest[Math.floor(i*rest.length/32)];
    return {id:"mock-home-"+(i+1),...at(home),kind:roll.pick(["House","House, weatherboard","House, brick","Townhouse"]),price:i%3 ? "$"+low.toLocaleString("en-AU") : "$"+low.toLocaleString("en-AU")+" to $"+(low+60000).toLocaleString("en-AU"),low,high:i%3 ? undefined : low+60000,
      beds,baths:roll.whole(1,3),cars:roll.whole(0,3),landM2:i%4 ? undefined : home.lotArea,status:i%9===4 ? "under-offer" : undefined,text:roll.pick(ads) || undefined,photos:pictures(roll.whole(0,29),roll.whole(1,5)),
      agent:agents[i%3],opens:i%2 ? opens([roll.whole(1,10),"13:00","13:30"]) : undefined};
  });
  writeFileSync(file,JSON.stringify({format:1,source:{name:"Mock listings, made up",licence:"Every home here is invented",link:"https://example.com/mock-listings",mayShow:true,asOf:day(1),showUntil:day(-60)},homes:[...special,...usual]},null,1));
}
