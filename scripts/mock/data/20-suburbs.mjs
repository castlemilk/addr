// The national suburb release: every page about a suburb or a council reads it. scripts/mock/lib/places.mjs invents the
// country, and suburbs.py writes it with the real release's schema, layer checks, map packing and sales matching.
import { rmSync,writeFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { country,find,label,priceSource } from "../lib/places.mjs";
import { extras,pfi } from "../lib/property.mjs";

export const about="suburbs, councils and their address lists";
const sort=(number,unit)=>(number+" "+(unit ?? "")).replace(/\d+/g,n=>n.padStart(10,"0"));

/** Mooroolbark's homes and the shops beside them, as the property registers have them. A record that both hold is one address here. */
function district(world,parcels) {
  const roll=world.dice("register"),{sal,postcode}=world.place;
  const row=(uuid,id,unit,number,street,title,[lon,lat],ring,measured,rest)=>{
    const text=ring && JSON.stringify({type:"Polygon",coordinates:[ring]}),parcel=text ? world.sha(text) : null,blank={area:null,built:null,grade:null,canopy:null,frontage:null,roof:null};
    if (parcel) parcels[parcel]=text;
    return {uuid,peer:null,id,sal,title,unit,number,street,postcode,lon,lat,parcel,link:"one_register",status:parcel ? "one_building_candidate" : "no_property_match",...(parcel ? {...measured,grade:+roll.between(.4,14).toFixed(2)} : blank),street_sort:sort(number,unit),...rest};
  };
  const homes=world.homes.map((h,i)=>{
    const crowns=h.trees.reduce((all,t)=>all+Math.PI*t.radius**2,0);
    return row(h.uuid,h.id,h.unit ?? "",h.number,h.street,h.address,h.point,h.lot,{area:h.lotArea,built:h.house ? +(h.house.area/h.lotArea*100).toFixed(1) : 0,canopy:+Math.min(100,crowns/h.lotArea*100).toFixed(1),frontage:h.front.length,roof:h.house?.area ?? null},
      h.lot ? {peer:"vicmap-addr-"+pfi(i),link:"name_and_property",...(h.unit ? {status:"shared_site"} : !h.house && {status:"no_building_observed"})} : {link:"no_exact_active_name"});
  });
  // The shops are only in the government register, and one pin is on the road.
  const shops=extras.filter(e=>e.ring).map(e=>{
    const [,,w,h]=e.lot,local=["parent","townhouse","moved"].includes(e.kind);
    return row(local ? e.uuid : "vicmap-addr-"+e.pfi,local ? e.id : e.pfi,(e.unit ?? "").replace("UNIT ",""),e.number,e.street,e.address,e.pin,e.ring,{area:w*h,built:e.kind==="reserve" ? 0 : 62,canopy:e.kind==="reserve" ? 48 : 0,frontage:w,roof:e.kind==="reserve" ? null : Math.round(w*h*.62)},
      local && {link:e.kind==="moved" ? "position_conflict" : "one_register",...(e.kind==="moved" && {status:"address_point_outside"})});
  });
  return [...homes,...shops];
}

/** Address lists for four invented suburbs: thousands of pins, a mixed one, a single address, and one where no lot matched. */
function others(world,parcels) {
  const list=[];
  let id=920001;
  const add=(s,number,street,[lon,lat],{unit="",wide=.00016,lot=true,...rest}={})=>{
    const roll=world.dice("address "+id),name=world.uuid("address "+id),[w,h]=[wide,wide*.8],ring=[[lon-w,lat-h],[lon+w,lat-h],[lon+w,lat+h],[lon-w,lat+h],[lon-w,lat-h]].map(p=>p.map(n=>+n.toFixed(7)));
    const text=lot===true ? JSON.stringify({type:"Polygon",coordinates:[ring]}) : lot || null,parcel=text && world.sha(text),area=Math.round(4*w*h*111320*110990*Math.cos(lat*Math.PI/180)),built=roll.between(12,58);
    if (parcel) parcels[parcel]=text;
    list.push({uuid:name,peer:null,id:id++,sal:s.sal,title:(unit && "UNIT "+unit+" ")+number+" "+street+", "+s.name+" "+s.state+" "+s.postcodes[0],unit,number:String(number),street,postcode:s.postcodes[0],lon:+lon.toFixed(7),lat:+lat.toFixed(7),
      status:parcel ? "one_building_candidate" : "no_property_match",link:"one_register",parcel,area:parcel ? area : null,built:parcel ? +built.toFixed(1) : null,grade:parcel && roll.chance(.9) ? +roll.between(.1,22).toFixed(2) : null,canopy:parcel ? +roll.between(0,60).toFixed(1) : null,
      frontage:parcel && roll.chance(.8) ? +roll.between(6,34).toFixed(1) : null,roof:parcel ? +(area*built/100).toFixed(1) : null,street_sort:sort(number,unit),...rest});
    return text;
  };
  const big=find("big"),across=112,step=.00026;
  for (let row=0;row<across;row++) for (let n=0;n<across;n++) add(big,n*2+1+row%2,"PINFULL "+(row+1)+(["ST","ND","RD"][row%10-0] && ![10,11,12].includes(row%100) ? ["ST","ND","RD"][row%10] : "TH")+" ROAD",[big.lon+(n-across/2)*step,big.lat+(row-across/2)*step*.85],{wide:.00012});
  const some=find("some"),streets=["DRAFT CRESCENT","NOTIONAL WAY","SKETCH LANE","WHIMSY COURT"];
  for (const [row,street] of streets.entries()) for (let n=0;n<26;n++) add(some,n+1,street,[some.lon+(n-13)*.0004,some.lat+(row-2)*.0008],
    n%9===4 ? {lot:false} : n%11===7 ? {status:"boundary_review"} : n%13===5 ? {link:["ambiguous_name","position_conflict","different_site","pin_review"][row]} : {});
  // Forty flats on one pin, each on the same lot.
  let tower=true;
  for (let unit=1;unit<=40;unit++) tower=add(some,99,"TOWER PLACE",[some.lon,some.lat+.003],{uuid:world.uuid("tower "+unit),unit:String(unit),lot:tower,wide:.0004,status:"shared_site"});
  // Two records with one name, and three pins that fall outside the suburb.
  add(some,7,"TWICE STREET",[some.lon+.004,some.lat+.003],{link:"ambiguous_name"});add(some,7,"TWICE STREET",[some.lon+.0042,some.lat+.003],{link:"ambiguous_name"});
  for (let n=0;n<3;n++) add(some,n*2+1,"OUTSIDE THE LINES ROAD",[some.bounds[2]+.004+n*.0004,some.lat],{status:"address_point_outside",link:"address_point_outside",lot:n>0});
  const single=find("single"),bare=find("noLots");
  add(single,1,"ONLY STREET",[single.lon,single.lat]);
  for (let n=1;n<=9;n++) add(bare,n,"UNMATCHED ROAD",[bare.lon+n*.0004,bare.lat],{lot:false});
  return list;
}

/** Sales for the price estimate. Most of Mooroolbark's houses pass its tests. A few are asked for one, and the rest have none. */
function sales(world,addresses) {
  const roll=world.dice("sales"),day=n=>world.daysAgo(n).slice(0,10),approval={source:label,licence:label,attribution:"invented sales",asOf:day(4),sha256:world.sha("sales")},rows=[];
  const add=(a,split,ago,price,type="house",building=a.roof)=>rows.push({id:"mock-"+split+"-"+a.id,uuid:a.uuid,sal_code:a.sal,type,lon:a.lon,lat:a.lat,land_m2:a.area,building_m2:building,split,price:price ?? null,sold_on:ago ? day(ago) : null,label:a.title,approval});
  const houses=addresses.filter(a=>a.sal===world.place.sal && a.status==="one_building_candidate"),example=houses.findIndex(a=>a.id===29790),rest=houses.toSpliced(example,1);
  add(houses[example],"subject");
  for (const a of rest.slice(0,3)) add(a,"subject");
  for (const a of rest.slice(3,63)) add(a,"train",roll.whole(95,350),Math.round(roll.between(782,868))*1000);
  for (const a of rest.slice(63,93)) add(a,"test",roll.whole(8,80),Math.round(roll.between(790,860))*1000);
  // Too few flats have sold in Sampleton to say anything.
  const flats=addresses.filter(a=>a.sal===find("some").sal && a.parcel && !a.unit && a.status==="one_building_candidate" && a.link==="one_register");
  for (const a of flats.slice(0,3)) add(a,"train",roll.whole(100,300),Math.round(roll.between(410,470))*1000,"unit",80);
  add(flats[3],"subject",0,null,"unit",80);
  return rows;
}

export async function build({data,world,python}) {
  const {suburbs,councils}=country(),parcels={},own=district(world,parcels),added=others(world,parcels),addresses=[...own,...added];
  const credit=(id,what,vintage,count=suburbs.length)=>({id,attribution:label+" · "+what,licence:label,vintage,url:"https://example.org/mock/"+id,count,sha256:world.sha(id)});
  const last=new Date().getFullYear()-1,priced=suburbs.reduce((n,s)=>n+s.market.length,0);
  const sources=[credit("census","people and homes","2021"),credit(priceSource,"house medians",last+"-12-31",priced),credit("vg_vic","house medians, Victoria",last+"-12-31",priced),credit("vg_sa","house medians, South Australia",last+"-12-31",priced),
    credit("boundaries","suburb outlines","2021"),credit("postcodes","postcodes","2021"),credit("lga","council areas","2024"),credit("councils","council facts","2024",councils.length),credit("websites","council websites","2026-09",councils.length),
    credit("amenities","shops, schools and parks",world.daysAgo(100).slice(0,7)),credit("nbn","broadband","2024"),credit("archetypes","kinds of place",world.daysAgo(100).slice(0,7)),credit("elevation","ground heights","v1.0"),credit("hazards","hazard maps",world.daysAgo(80).slice(0,7)),
    credit("planning","zones and heritage",world.daysAgo(80).slice(0,7),suburbs.filter(s=>s.planning).length),credit("heat","tree cover and heat","2018 layer",suburbs.filter(s=>s.heat).length),credit("listings","homes advertised",world.daysAgo(9).slice(0,10),suburbs.filter(s=>s.listings).length),
    credit("addresses","address lists","Installed register",addresses.length)];
  const info=c=>({...c,code:undefined,website:undefined,dwellings:suburbs.filter(s=>s.lga.lga===c.code).reduce((n,s)=>n+(s.census.dwelling_count ?? 0),0)});
  const base=data("suburbs","current.json").replace(/\/current\.json$/,""),input=data("suburbs","mock-input.json");
  writeFileSync(input,JSON.stringify({label,createdAt:world.daysAgo(2),sources,parcels,addresses,sales:sales(world,addresses),
    replanned:["mooroolbark","partial","high"].map(key=>find(key).sal),
    councils:councils.map(c=>({code:c.code,info:info(c)})),
    suburbs:suburbs.map(({rings,noBoundary,info:own,lga,...s})=>({...s,listings:s.listings,geometry:noBoundary ? null : rings.length>1 ? {type:"MultiPolygon",coordinates:rings} : {type:"Polygon",coordinates:rings[0]},
      council:{...lga,...info(own),...(own.website && {website:own.website})}}))}));
  await python("scripts.mock.data.suburbs",[input,base]);
  rmSync(input);
  writeFileSync(data("suburbs","last-refresh.json"),JSON.stringify({at:world.daysAgo(2),success:true,action:"refresh",durationSeconds:38.2}));

  // A home in an address list opens in the register the reports read, so the added ones go in there too.
  const db=new DatabaseSync(data("australia_geo.db"));
  db.exec("PRAGMA busy_timeout=5000; BEGIN IMMEDIATE");
  db.prepare("DELETE FROM addresses WHERE id BETWEEN 920001 AND 949999").run();
  const put=db.prepare("INSERT INTO addresses(id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon) VALUES(?,?,?,?,?,?,?,?,?,?,?)");
  const places=new Map(suburbs.map(s=>[s.sal,s]));
  for (const a of added) put.run(a.id,a.uuid,a.unit || null,a.number,a.street,places.get(a.sal).name,places.get(a.sal).state,a.postcode,a.title,a.lat,a.lon);
  db.exec("COMMIT");db.close();
}
