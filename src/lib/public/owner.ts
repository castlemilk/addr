// What only the owner of addr can say. The privacy and terms pages print these, and a gap stops a launch
// (src/lib/public/start.ts). They are public, so put nothing here that shouldn't be on the site.
export type Owner={
  /** The person or company that runs addr, as it should appear in the terms, with an ABN if there is one. */
  name:string;
  /** Its own website. The name links there. */
  site:string;
  /** An email address people can write to about privacy, corrections and takedowns. */
  contact:string;
  /** The state or territory whose law covers the terms, in words. */
  law:string;
  /** Who hosts the server, and the city it is in. */
  host:string;
  /** How long the host, and any gateway in front of the site, keep records of visits, such as "seven days". */
  records:string;
  /** The day these pages take effect, as YYYY-MM-DD. */
  from:string;
};
export const owner:Owner={
  name:"Gamma Systems Pty Ltd",site:"https://beneb.systems",contact:"ben@beneb.systems",law:"Victoria",
  host:"Vultr, in Sydney, Australia",records:"",from:"",
};

const asks:Record<keyof Owner,string>={
  name:"the legal name of whoever runs addr",site:"their website",contact:"a contact email address",law:"the state whose law applies",
  host:"the hosting company and city",records:"how long the network in front of the site keeps records of visits",from:"the date these pages take effect",
};
export const unanswered=(o:Owner=owner)=>(Object.keys(asks) as (keyof Owner)[]).filter(key=>!o[key].trim()).map(key=>asks[key]);
/** The answer, or a plain mark that one is still needed. */
export const said=(key:keyof Owner)=>owner[key].trim() || "[to be added: "+asks[key]+"]";
