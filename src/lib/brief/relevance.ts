import { localStory } from "../community/dialogue";
import type { Entry } from "../updates/model";
import type { Group } from "./week";

// The full archive keeps every announcement. A broad council feed may
// cover hundreds of towns, so use the weekly reminder for practical changes
// to homes, services and public places. A title never changes the geography.
const housing=/\b(housing|(?:\d+|new|more|affordable|social) homes|home ownership|first home|rentals?|tenan(?:ts?|cies|cy)|dwellings?|residential|ratepayers?|council rates|property valuations?|affordable accommodation)\b/i;
const planning=/\b(planning|development (?:applications?|control|proposals?)|rezoning|zoning|subdivisions?|land use|permits?|building (?:approvals?|rules|works)|council budget|public exhibition|consultation|feedback|have your say|public notices?)\b/i;
const works=/\b(infrastructure|works|roadworks?|roads?|drainage|water (?:supply|restrictions?|testing|mains?)|sewer(?:age)?|stormwater|flood studies|reconstruction|reopens?|upgrades?|renewal|lighting)\b/i;
const transport=/\b(paths?|footpaths?|walkways?|cycleways?|bike lanes?|bridges?|crossings?|intersections?|traffic|speed limits?|public transport|bus (?:routes?|stops?|services?)|trains?)\b/i;
const amenities=/\b(services?|recreation|tree canopy|public (?:lands?|spaces?)|open space|play spaces?|reserves?|wetlands?|waterways?|beach access|community facilities)\b/i;
const general=/\b(mayoral (?:column|minute|message)|(?:mayor|president)(?:’s|'s)? (?:column|message|report|diary)|message from (?:the |our )?mayor|a minute with|christmas message|season.s greetings|job opportunities|vacancies|newsletter|chief executive|ceo|citizen of the year|competitions?|winners?)\b/i;

export function weeklyGroup(item:Pick<Entry,"title"|"category"|"scopes"|"observation"|"closesOn">):Group|undefined {
  if (item.observation || item.category==="market") return "housing";
  const broad=item.category==="council" && item.scopes[0].level==="council" && !item.closesOn;
  if (item.category==="council" && !item.closesOn && general.test(item.title)) return;
  if (housing.test(item.title)) return "housing";
  if (!broad || [planning,works,transport,amenities].some(group=>group.test(item.title)) || localStory(item.title)) return "projects";
}
