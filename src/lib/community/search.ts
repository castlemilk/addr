import { addressPartsForLookup, type Match } from "../address-matches";
import { streetLabel } from "../suburbs/format";
import { regionBounds, stateNames, states } from "../suburbs/types";
import { hasOriginalLandscape } from "./landscapes";
import { australia, streetKey, type PlaceChoice } from "./model";

// The landing lookup and the community picker must agree on the same place,
// including the suburb that disambiguates a street and the exact property UUID.
export function matchPlace(item:Match):PlaceChoice | undefined {
  if (item.stateArea===australia.key) return australia;
  if (item.stateArea) return {key:item.stateArea,label:item.title,level:"state"};
  if (item.locality) {
    const {street,sal}=item.locality;
    return {key:street ? streetKey(sal,street) : sal,label:street ? streetLabel(street) : item.title,
      landscape:!street && hasOriginalLandscape(sal) ? sal : undefined,
      level:street ? "street" : "suburb"};
  }
  if (item.type==="address" && item.uuid && !item.suggestion) {
    const name=streetLabel(addressPartsForLookup(item.title).street);
    return {key:item.uuid,label:name+(item.ambiguous?" · "+item.id:""),level:"property"};
  }
}

// Offer real areas on focus without starting a community session. An exact
// country query opens the national feed even when a suburb starts with Australia.
export function communityAreas(term:string): Match[] | undefined {
  if (term && !/^(au|australia)$/i.test(term)) return;
  const areas = [{key:australia.key,label:australia.label}];
  if (!term) areas.push(...states.map(key => ({key,label:stateNames[key]})));
  return areas.map(({key:code,label},index) => {
    const [west,south,east,north] = regionBounds(code);
    return {
      type:"place", stateArea:code, id:-1-index, lat:(south+north)/2, lon:(west+east)/2,
      title:label,
      subtitle:code===australia.key ? "National community" : code,
    };
  });
}

export function communityMatches(results: Match[]) {
  return results.flatMap(item => {
    const place = matchPlace(item);
    return place ? [{...item, place}] : [];
  });
}
