// The address and place register that search, the 3D map and the CRM read. Its tables come from addr's own importer.
// The importer also needs a downloader (overturemaps) that addr doesn't list, so that one import is left empty.
// The CRM keeps its records in the same file, and its tables come from the service that serves it.
import { DatabaseSync } from "node:sqlite";
import { readFileSync,rmSync } from "node:fs";
import path from "node:path";

export const about="addresses, places and CRM records";

// A made-up town a long way off. Its addresses are in no other register, so they show what search and the map do with an
// address addr knows nothing more about, with two that read the same, and with one that has no number.
const away=[{id:990001,number:"27",street:"MOCKINGBIRD PARADE",at:[146.1,-25.1]},{id:990002,number:"5",street:"TWICE STREET",at:[146.101,-25.1]},{id:990003,number:"5",street:"TWICE STREET",at:[146.106,-25.103]},
  {id:990004,number:null,street:"NO NUMBER ROAD",at:[146.108,-25.1]}];

function crm(db,root,world) {
  const schema=readFileSync(path.join(root,"internal/crm/store.go"),"utf8").match(/const schema = `([^`]+)`/)?.[1];
  if (!schema) throw Error("The CRM's tables have moved. Look in internal/crm.");
  db.exec(schema);
  const {homes,at,daysAgo,people}=world,house=homes.filter(h=>h.kind==="house" && h.id!==29790),example=homes.find(h=>h.id===29790);
  const meta=db.prepare("INSERT INTO crm_address_meta VALUES(?,?,?,?,?,?,?,?,?)"),when=n=>daysAgo(n).slice(0,11)+"02:15:00Z";
  const about=(home,status,owner,email,phone,notes,tags,days)=>meta.run(home.id,status,owner,email,phone,notes,JSON.stringify(tags),when(days),"local-admin");
  const feature=db.prepare("INSERT INTO crm_features(address_id,kind,geometry_json,label,properties,updated_at,updated_by) VALUES(?,?,?,?,?,?,?)");
  const draw=(home,kind,geometry,label,properties={},days=2)=>feature.run(home.id,kind,JSON.stringify(geometry),label,JSON.stringify(properties),when(days),"local-admin");
  const poi=db.prepare("INSERT INTO crm_pois(name,category,address_text,lat,lon,phone,website,address_id,notes,updated_at,updated_by) VALUES(?,?,?,?,?,?,?,?,?,?,?)");
  const mark=(home,name,category,more={})=>poi.run(name,category,home.address,home.point[1],home.point[0],more.phone ?? null,more.website ?? null,home.id,more.notes ?? null,when(more.days ?? 4),more.by ?? "local-admin");
  const polygon=(...rings)=>({type:"Polygon",coordinates:rings}),round=(x,y,r,n=14)=>{const ring=Array.from({length:n},(_,i)=>at(x+r*Math.cos(i*2*Math.PI/n),y+r*Math.sin(i*2*Math.PI/n)));return [...ring,ring[0]];};
  const roof=(h,out=.4)=>polygon(world.box(h.house.x-out,h.house.y-out,h.house.w+2*out,h.house.h+2*out));

  // Everything the panel can hold: a full record, each kind of boundary, and a report from the pipeline.
  about(example,"won",people[0],"pat@example.com","0400 000 000","Mock note. The side gate sticks, so use the front path.",["mock","sample home","solar"],1);
  draw(example,"tree",polygon(round(example.house.x-2,example.house.y-6,2.4)),"front tree",{source:"reviewer",height_m:"6.5"});
  draw(example,"tree",{type:"MultiPolygon",coordinates:[[round(example.house.x+4,example.house.y+22,2,24),round(example.house.x+4,example.house.y+22,.7).reverse()],[round(example.house.x+9,example.house.y+22,1.4)]]},"two crowns, one with a gap",{source:"reviewer"});
  draw(example,"object",polygon(world.box(example.house.x+1,example.house.y+1,example.house.w-2,example.house.h-2)),"roof-box proposal",{source:"proposal"});
  mark(example,"Mock letterbox","access",{notes:"Left of the drive."});
  mark(example,"Placeholder meter box","utilities",{phone:"0400 000 000",website:"https://example.com/meter"});
  mark(example,"Roof check, mock run 7","pipeline-checkpoint",{notes:"3 of 4 mock faces agreed with the photo.\nOne ridge was left for a person to look at.",website:"data/reports/mock-run-7.html",by:"pipeline"});
  mark(example,"Roof check, mock run 6","pipeline-checkpoint",{notes:"An earlier mock run.",website:"https://example.com/mock-run-6",days:9,by:"pipeline"});

  // Two corrected roofs. The map and the roof reviews then use these in place of the outline from the tiles.
  draw(house[2],"roof",roof(house[2]),"moved to the eaves",{source:"reviewer",roof_material:"terracotta",roof_type:"hipped",eave_height:"3.1",ridge_height:"6"},6);
  draw(house[30],"roof",roof(house[30],.8),null,{},12);
  about(house[2],"quoted",people[1],"robin@example.com",null,"Asked for a price on the mock gutters.",[],6);

  // A record that is too long for every box it goes in.
  const long=house[8];
  about(long,"lead",people[6],"a.very.long.address.that.does.not.fit.in.the.box@placeholder.example.com","+61 400 000 000 extension 12345",("A long mock note about nothing in particular. ").repeat(40).trim(),Array.from({length:24},(_,i)=>"tag number "+(i+1)),20);
  for (let i=0;i<16;i++) draw(long,["tree","object"][i%2],polygon(round(long.house.x+(i%4)*3,long.house.y+Math.floor(i/4)*4,1.1)),i===3 ? "a label that goes on for a good deal longer than the row it sits in" : "mock shape "+(i+1),i===5 ? Object.fromEntries(Array.from({length:12},(_,n)=>["mock_key_"+n,"value "+n])) : {});
  for (let i=0;i<14;i++) mark(long,i===2 ? "A place whose name is far too long for the narrow row that it has to share with two buttons" : "Mock place "+(i+1),i%3 ? "sample" : null,{notes:i%2 ? "Mock note "+(i+1) : null});
  // A shape the editor can't open, a removed roof, and the other stages.
  draw(house[12],"object",{type:"LineString",coordinates:[at(0,0),at(5,5)]},"a line, not an outline");
  about(house[16],"suppressed",null,null,null,"The outline was a carport, not a house.",["no roof"],15);
  about(house[20],"lost",people[4],null,null,null,[],40);about(house[21],"archived",null,null,null,"Only a note.",[],200);about(house[22],null,people[7],null,null,null,["just a tag"],3);
  about(homes.find(h=>h.kind==="units"),"lead","Mock body corporate",null,null,"Twelve homes on one pin. This record is for the first.",["units"],8);
}

export async function build({data,run,root,world}) {
  const file=data("australia_geo.db");
  for (const end of ["","-wal","-shm"]) rmSync(file+end,{force:true});
  await run(root+"/scripts/ml/.venv/bin/python",["-c","import sqlite3,sys;sys.path.insert(0,'scripts');sys.modules['overturemaps']=sys;import ingest;db=sqlite3.connect(sys.argv[1]);ingest.init_db(db);db.commit();db.close()",file]);
  const db=new DatabaseSync(file),roll=world.dice("places");
  db.exec("BEGIN");
  const put=db.prepare("INSERT INTO addresses(id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon) VALUES(?,?,?,?,?,?,?,?,?,?,?)");
  for (const h of world.homes) put.run(h.id,h.uuid,h.unit,h.number,h.street,world.place.name,world.place.state,world.place.postcode,h.address,h.point[1],h.point[0]);
  for (const h of away) put.run(h.id,world.uuid("away "+h.id),null,h.number,h.street,"Sampleton","QLD","4999",(h.number ? h.number+" " : "")+h.street+", Sampleton QLD 4999",h.at[1],h.at[0]);
  const place=db.prepare("INSERT INTO places(uuid,name,category,brand,address_text,suburb,state,postcode,lat,lon) VALUES(?,?,?,?,?,?,?,?,?,?)");
  const kinds=[["Mock Primary School","school"],["Sample Family Clinic","clinic"],["Placeholder Pharmacy","pharmacy"],["Example Grocer","supermarket"],["Lorem Station","train_station"],["Made Up Reserve","park"],
    ["Pretend Bakery","bakery"],["Mockingbird Library","library"],["Sample Fuel","fuel"],["The Café With a Name So Long It Has To Wrap Somewhere Sensible","cafe"],["Io","restaurant"]];
  for (const [n,[name,kind]] of kinds.entries()) {
    const [lon,lat]=world.at(roll.between(-130,130),roll.between(-400,350));
    place.run(world.uuid("place "+n),name,kind,n%3 ? null : "Mock Brand",(n+1)+" "+world.streets[n%7],world.place.name,"VIC","3138",lat,lon);
  }
  db.prepare("INSERT INTO indexed_regions(name,bbox,place_count,address_count,created_at) VALUES(?,?,?,?,?)").run("Mock district",world.bounds.join(","),kinds.length,world.homes.length,world.daysAgo(3));
  crm(db,root,world);
  db.exec("COMMIT");db.close();
}
