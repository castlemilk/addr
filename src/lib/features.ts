import { COMPARE,COUNCILS } from "./council/links";
import { designLink,SAMPLE_ADDRESS } from "./explorer/street";
import { FIELDWORK_URL } from "./fieldwork-url";
import { historyLink } from "./history/links";
import { examples,scenarioLink } from "./scenarios/types";

export type Feature=[name:string,href:string];
export type Group={name:string;features:Feature[]};

const home="/reports/"+SAMPLE_ADDRESS.uuid,report=(part:string)=>home+"#"+part;
const sample="/map?address="+SAMPLE_ADDRESS.id+"&addressUuid="+SAMPLE_ADDRESS.uuid;
const design=(tool:string)=>designLink(SAMPLE_ADDRESS)+"&tool="+tool;
const suburb=(part="")=>"/suburbs/vic/mooroolbark"+(part && "#"+part);
const weather=(kind:"flood"|"heat"|"wind")=>{const e=examples.find(x=>x.scenario===kind) ?? examples[0];return scenarioLink(e,kind);};
const sites="/explore?view=sites",yarra=COUNCILS+"/vic/yarra-ranges";

/** Everything addr does, in the order someone meets it. Each opens on a real place, mostly 27 Cambridge Road. */
export const features:Group[]=[
  {name:"Finding a place",features:[["Search any address, street or suburb","/#search"],["Search by coordinates","/#search"],["Open a result as map, report or photos","/?open=report#search"],
    ["Browse states and suburbs","/suburbs"],["Colour suburbs by a measure","/suburbs?measure=population"],["A picture for every suburb","/#suburbs"],["Save places and searches","/reports"]]},
  {name:"A property",features:[["The short answers","/?open=report#search"],["Report overview",home],["Photo of the roof beside its model",sample+"&studio=photo"],["A 3D roof you can turn",sample+"&studio=1"],
    ["Roof size, pitch and height",report("roof")],["Ridges, hips, valleys and gutters",report("roof")],["How a roof is measured","/measured"],["Trees and their heights",report("trees")],
    ["Land, buildings and frontage",report("land")],["The home beside its street",home+"/street"],["The home beside nearby medians",report("benchmarks")],["Download or print a report",home]]},
  {name:"Sun and shade",features:[["Daylight through the year",report("light")],["Which roof faces see the sun, by hour",report("light")],["Sun on each roof face, January and July",report("roof")],
    ["Roof area over a chosen number of hours",report("roof")],["Shadows on the map",sample],["Tree shade on open ground",weather("heat")],["Test a new tree",weather("heat")],["Compare roof sun across many homes",sites+"&detail=roof&panel=results"]]},
  {name:"Rain and flood",features:[["Rain on the roof, by face",report("rain")],["Replay a recorded storm, hour by hour",design("storms")],["Compare rain gauges",design("storms")],["Creek levels and flow",design("storms")],
    ["Water level what-if",weather("flood")],["Flood overlay on the lot",report("services")],["What a flood overlay doesn’t say",home+"/street#flood"],["Drainage catchments",design("water")],["Creeks, ponds, dams and tanks",design("hydro")]]},
  {name:"Heat and wind",features:[["Block heat and block trees",sites+"&theme=heat"],["Heat on one block by the hour",weather("heat")],["Open paths by wind direction",weather("wind")]]},
  {name:"Ground",features:[["A ground line you can slide along",report("ground")],["Slope, fall and height range",report("ground")],["Survey marks nearby",report("ground")],["Terrain on the map",sample]]},
  {name:"Street, services and rules",features:[["Nature strip, path and trail",report("trees")],["Who supplies water and power",report("services")],["Pipes and drains crossing a block",design("services")],
    ["Zones and overlays",report("services")],["Setbacks and areas to leave out",design("planning")]]},
  {name:"Photos and value",features:[["Two dates under one slider",historyLink(SAMPLE_ADDRESS)],["Spots that changed colour",historyLink(SAMPLE_ADDRESS)],["Blocks with two clear dates",sites+"&theme=photos&minPhotoPercent=0&panel=results"],
    ["Comparable sales and a value range",report("value")],["Suburb price history",suburb("market")]]},
  {name:"Finding blocks",features:[["Ask in your own words",sites],["Every filter, from lot size to slope",sites+"&panel=filters"],["Draw an area on the map",sites],["Save a search and export the list",sites+"&panel=results"],["Compare properties in an area","/explore?view=area"]]},
  {name:"Trying a change",features:[["Move an extension around the block",design("proposal")],["Distance to every boundary",design("planning")],["Its shadow at any hour",design("proposal")],
    ["Runoff, a tank and rain",design("rain")],["Site report to print",designLink(SAMPLE_ADDRESS)]]},
  {name:"A suburb",features:[["People, ages, work and study",suburb("population")],["Homes and how they’re held",suburb("homes")],["Prices, rents and listings counted",suburb("market")],["Schools, shops, doctors and transport",suburb("lifestyle")],
    ["Land, heat, trees, flood and fire",suburb("environment")],["Zones, heritage and council",suburb("planning")],["Every address, on a map",suburb("properties")],["Compare up to four suburbs","/suburbs#compare"],
    ["Mooroolbark from above",suburb()+"/above"],["How sure the scan is",suburb()+"/scan"]]},
  {name:"People and news",features:[["Communities, from country to street","/community"],["Posts, votes, topics and sources","/community?place=21755"],["A street or suburb through the day","/community?place=21755"],["Draft a question and its answers","/community?view=topics&place=21755"],
    ["Updates from council and government","/community?view=updates&place=21755"],["Local brief","/brief?place=21755"],["Weekly digest and alerts","/brief/weekly"],["Following, my threads and replies","/community?view=following"]]},
  {name:"For councils",features:[["Analyse my council, or compare it",COUNCILS],["A council at a glance, and what stands out",yarra],["A council by land type, people, homes or overlays",yarra+"/land"],["Filters from any lens, added together",yarra+"/people?where=bushfire.4"],
    ["Where two things overlap in a council",yarra+"/homes#overlap"],["A council’s suburbs as a spreadsheet",yarra+"/land#suburbs"],["Up to four councils side by side",COMPARE+"?with=vic/yarra-ranges,vic/maroondah"],["A council beside the ones next door",COMPARE+"?with=vic/yarra-ranges"]]},
  {name:"The workbench",features:[["Map with every layer","/map"],["Mooroolbark register","/mooroolbark"],["Scene review and labels","/scenes"],["Review queues","/queues"],["Processing map and queue","/scenes/processing"],
    ["A second look at small roofs","/queues/small-roofs"],["Scan a new area","/scenes/new"],["Training coverage","/scenes/training"],["Roof reviews","/reviews"],["Fieldwork, for drawing on photos",FIELDWORK_URL]]},
];

/** Listed only while there are homes to show. */
export const forSale:Group={name:"Homes for sale",features:[["Homes in order of their sun, hour by hour","/homes"],["Homes on gentle ground, big blocks or outside flood controls","/homes"],["What an ad says, checked","/homes"]]};
