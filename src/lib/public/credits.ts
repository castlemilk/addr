import { snapshot } from "../suburbs/database";
import { creditLine } from "../updates/model";
import { withReader } from "../updates/database";

export const licences:Record<string,string>={
  "CC BY 4.0":"https://creativecommons.org/licenses/by/4.0/","CC BY":"https://creativecommons.org/licenses/by/4.0/",
  "ODbL":"https://opendatacommons.org/licenses/odbl/1-0/","CC0 1.0":"https://creativecommons.org/publicdomain/zero/1.0/",
};

/** Every source in the installed release, as its publisher asks to be named. */
export function dataCredits() {
  try { return snapshot().release.sources.map(({id,attribution,licence,url,vintage})=>({id,attribution,licence,url,vintage})); }
  catch { return []; }
}

/** Every publisher in the news archive. */
export function newsCredits() {
  try {
    return withReader(db=>db?.prepare("SELECT id,name,url,credit,success FROM sources ORDER BY name,id").all().map(row=>({
      id:String(row.id),name:String(row.name),url:String(row.url),credit:row.credit ? creditLine(String(row.credit),undefined,row.success as number|null) : undefined,
    })) ?? []);
  } catch { return []; }
}
