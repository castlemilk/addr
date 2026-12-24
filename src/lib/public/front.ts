import { withReader } from "../updates/database";
import { australia } from "../community/model";
import { places } from "../landing-places";
import { snapshot } from "../suburbs/database";
import type { Suburb } from "../suburbs/types";
import type { Entry,Publisher } from "../updates/model";
import { readUpdates } from "../updates/read";

export type Facts=Pick<Suburb,"population"|"medianAge"|"price"|"period"|"frequency"|"medianRent"|"elevationM"> & {
  path:string;houses:number|null;mortgage:number|null;outright:number|null;rented:number|null};
export type Front={suburbs?:number;priced?:number;facts:Record<string,Facts>;news:(Entry & {from:Publisher|undefined})[]};

/** The figures the public front page shows, each from the installed release. A missing one leaves its line out. */
export function front():Front {
  const result:Front={facts:{},news:[]};
  try {
    const {db,release,manifest}=snapshot();
    result.suburbs=release.geographicLocalities;
    result.priced=manifest.marketLocalities;
    const read=db.prepare("SELECT summary,json_extract(evidence,'$.census') AS census FROM locality JOIN profile USING(sal) WHERE sal=?");
    for (const {sal} of places) {
      const row=read.get(sal);
      if (!row) continue;
      const {population,medianAge,price,period,frequency,medianRent,elevationM,state,slug}:Suburb=JSON.parse(String(row.summary));
      const census=JSON.parse(String(row.census ?? "{}"));
      result.facts[sal]={population,medianAge,price,period,frequency,medianRent,elevationM,path:"/suburbs/"+state.toLowerCase()+"/"+slug,
        houses:census.pct_separate_house ?? null,mortgage:census.pct_owned_mortgage ?? null,outright:census.pct_owned_outright ?? null,rented:census.pct_rented ?? null};
    }
  } catch { /* The page still has its search and prints. */ }
  try {
    if (withReader(db=>!!db)) {
      const {results,sources}=readUpdates(new URLSearchParams(),[[australia]]);
      result.news=results.filter(item=>!item.withdrawn).slice(0,4).map(item=>({...item,from:sources.find(source=>source.id===item.source)}));
    }
  } catch { /* News has a page of its own to say what's wrong. */ }
  return result;
}
