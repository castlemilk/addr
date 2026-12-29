import { addressSuggestions } from "../address-catalogue";
import { numberedAddress, type Location, type Match } from "../address-matches";
import { findStreets } from "./addresses";
import { councilMatches,nearSuburbs } from "./near";
import { searchSuburbs } from "./search";
import { words } from "./database";
import { count } from "./format";
import { regionBounds,stateCode,stateNames,states,type CouncilMatch,type Suburb } from "./types";

function destination(s:Suburb,street?:string):Match {
  return {id:-Number(s.salCode),lat:s.lat,lon:s.lon,title:street||s.name,type:"place",
    subtitle:[street ? s.name : "Suburb",s.state,s.postcodes.slice(0,3).join(", ")].filter(Boolean).join(" · "),
    locality:{state:s.state,slug:s.slug,sal:s.salCode,street}};
}

const council=(c:CouncilMatch):Match=>({id:-1e6-(Number(c.code.replace(/\D/g,"")) || 0),lat:0,lon:0,title:c.name,type:"place",
  subtitle:["Council",c.state,count(c.suburbs,"suburb")].join(" · "),council:c.path});

export function globalSuggestions(query:string,point?:Location):Match[] {
  // Do not delay or displace an exact address with a similarly named suburb.
  const numbered=numberedAddress(query);
  const possibleCode=/^\d{4,5}(?:$|[\s,])/.test(query);
  if (!query || (numbered && !possibleCode)) return addressSuggestions(query,point);
  const results:Match[]=[];
  let guess=false;
  try {
    const {results:matches,release}=searchSuburbs({q:query,limit:8});
    const state=stateCode(words(query));
    if (state) {
      const [west,south,east,north]=regionBounds(state);
      results.push({type:"place",stateArea:state,id:-1-states.indexOf(state),title:stateNames[state],
        subtitle:state+" · "+count(release.states[state],"locality","localities"),
        lat:(south+north)/2,lon:(west+east)/2});
    }
    const streets=findStreets(query,4);
    for (const s of matches) {
      const row=destination(s);
      const same=matches.filter(other=>words(other.aliases[0])===words(s.aliases[0]));
      row.ambiguous=same.length>1 || (/^\d{4}$/.test(query) && matches.length>1);
      results.push(row);
    }
    for (const {suburb,street,count:homes} of streets) {
      const row=destination(suburb,street);
      row.subtitle+=" · "+count(homes,"address","addresses");
      row.ambiguous=streets.some(item=>item.street===street && item.suburb.salCode!==suburb.salCode);
      results.push(row);
    }
    // A council comes first when someone typed its whole name and no suburb has the same one.
    const areas=councilMatches(query),named=matches.some(s=>s.aliases.some(name=>words(name)===words(query)));
    for (const c of areas) if (c.exact && !named) results.unshift(council(c)); else results.push(council(c));
    guess=!results.length;
  } catch {
    // Existing address search also runs on installations without a national release.
  }
  try {
    const addresses=addressSuggestions(query,point);
    // Nothing has this name. A suburb spelt almost the same is a better guess than a street in it.
    if (guess && (!addresses.length || addresses[0].suggestion)) try {
      results.push(...nearSuburbs(query).map(s=>({...destination(s),suggestion:true})));
    } catch {
      // The addresses still answer without the names.
    }
    const exactNumber=numbered && !/^\d{4,5}$/.test(query) && addresses.length && !addresses[0].suggestion;
    return (exactNumber ? [...addresses,...results] : [...results,...addresses]).slice(0,15);
  }
  catch (error) { if (results.length) return results; throw error; }
}
