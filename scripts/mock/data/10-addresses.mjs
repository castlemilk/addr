// The address and place register that search, the 3D map and the CRM read. Its tables come from addr's own importer.
// The importer also needs a downloader (overturemaps) that addr doesn't list, so that one import is left empty.
import { DatabaseSync } from "node:sqlite";
import { rmSync } from "node:fs";

export const about="addresses and places";
export async function build({data,run,root,world}) {
  const file=data("australia_geo.db");
  for (const end of ["","-wal","-shm"]) rmSync(file+end,{force:true});
  await run(root+"/scripts/ml/.venv/bin/python",["-c","import sqlite3,sys;sys.path.insert(0,'scripts');sys.modules['overturemaps']=sys;import ingest;db=sqlite3.connect(sys.argv[1]);ingest.init_db(db);db.commit();db.close()",file]);
  const db=new DatabaseSync(file),roll=world.dice("places");
  db.exec("BEGIN");
  const put=db.prepare("INSERT INTO addresses(id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon) VALUES(?,?,?,?,?,?,?,?,?,?,?)");
  for (const h of world.homes) put.run(h.id,h.uuid,h.unit,h.number,h.street,world.place.name,world.place.state,world.place.postcode,h.address,h.point[1],h.point[0]);
  const place=db.prepare("INSERT INTO places(uuid,name,category,brand,address_text,suburb,state,postcode,lat,lon) VALUES(?,?,?,?,?,?,?,?,?,?)");
  const kinds=[["Mock Primary School","school"],["Sample Family Clinic","clinic"],["Placeholder Pharmacy","pharmacy"],["Example Grocer","supermarket"],["Lorem Station","train_station"],["Made Up Reserve","park"],
    ["Pretend Bakery","bakery"],["Mockingbird Library","library"],["Sample Fuel","fuel"],["The Café With a Name So Long It Has To Wrap Somewhere Sensible","cafe"],["Io","restaurant"]];
  for (const [n,[name,kind]] of kinds.entries()) {
    const [lon,lat]=world.at(roll.between(-130,130),roll.between(-400,350));
    place.run(world.uuid("place "+n),name,kind,n%3 ? null : "Mock Brand",(n+1)+" "+world.streets[n%7],world.place.name,"VIC","3138",lat,lon);
  }
  db.prepare("INSERT INTO indexed_regions(name,bbox,place_count,address_count,created_at) VALUES(?,?,?,?,?)").run("Mock district",world.bounds.join(","),kinds.length,world.homes.length,world.daysAgo(3));
  db.exec("COMMIT");db.close();
}
