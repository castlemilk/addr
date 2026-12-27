// The property registers: the local one, the government one for the whole suburb, street frontages and the Explorer
// index of each. addr's own Python builders make them from made-up source files.
import { DatabaseSync } from "node:sqlite";
import { extras,plan } from "../lib/property.mjs";

export const about="property registers, frontages and tree survey";
export async function build({data,python,world}) {
  plan(data);
  const db=new DatabaseSync(data("australia_geo.db"));
  // The real register spells suburbs in capitals and units with their type, and the importers match on both.
  db.exec("UPDATE addresses SET suburb=upper(suburb) WHERE suburb<>upper(suburb);UPDATE addresses SET unit='UNIT '||unit WHERE unit GLOB '[0-9]*'");
  const put=db.prepare("INSERT OR REPLACE INTO addresses(id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon) VALUES(?,?,?,?,?,'MOOROOLBARK','VIC',?,?,?,?)");
  for (const e of extras) if (["parent","townhouse","moved"].includes(e.kind)) put.run(e.id,e.uuid,e.unit ?? null,e.number,e.street,world.place.postcode,e.address,e.pin[1],e.pin[0]);
  db.close();
  await python("scripts.mock.data.property",["registers"]);
}
