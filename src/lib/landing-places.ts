import type { states } from "./suburbs/types";

type Place={sal:string;name:string;state:(typeof states)[number]};

// ABS localities whose own print ships with every checkout. The landing page
// can show them without the national snapshot or the image host.
export const places:Place[]=[
  {sal:"21755",name:"Mooroolbark",state:"VIC"},{sal:"10463",name:"Bondi Beach",state:"NSW"},{sal:"70005",name:"Alice Springs",state:"NT"},
  {sal:"60276",name:"Hobart",state:"TAS"},{sal:"20766",name:"Docklands",state:"VIC"},{sal:"30379",name:"Brisbane City",state:"QLD"},
  {sal:"51230",name:"Perth",state:"WA"},{sal:"40002",name:"Adelaide",state:"SA"},
];
export const morePlaces:Place[]=[
  {sal:"10166",name:"Balmain East",state:"NSW"},{sal:"22315",name:"Southbank",state:"VIC"},{sal:"20774",name:"Donvale",state:"VIC"},
  {sal:"14024",name:"Ultimo",state:"NSW"},{sal:"22086",name:"Point Cook",state:"VIC"},{sal:"10906",name:"Chippendale",state:"NSW"},
  {sal:"21165",name:"Heathmont",state:"VIC"},{sal:"22174",name:"Ringwood",state:"VIC"},{sal:"13297",name:"Pyrmont",state:"NSW"},
  {sal:"22685",name:"Wantirna",state:"VIC"},{sal:"22757",name:"West Melbourne",state:"VIC"},{sal:"22176",name:"Ringwood North",state:"VIC"},
];
// The locality code finds one place, even where a name is shared between states.
export const placeSearch=(sal:string)=>"/suburbs?"+new URLSearchParams({q:sal});
