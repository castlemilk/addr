// The made-up country behind the suburb, council and news data. Each state is a crooked grid of invented suburbs, and a
// council is a block of it, so neighbours share an edge the way real ones do. Only Mooroolbark, the states and four council
// names that the council view and /everything open with are real words. Every figure is made up. Codes start at 9001 in each state, past the last real one.
import * as world from "../world.mjs";

export const label="Mock source, made up";
/** Its own name, so no page credits a Valuer-General with a made-up price. */
export const priceSource=label+" · house prices";
export const states=["NSW","VIC","QLD","SA","WA","TAS","NT","ACT"];
const names={NSW:"New South Wales",VIC:"Victoria",QLD:"Queensland",SA:"South Australia",WA:"Western Australia",TAS:"Tasmania",NT:"Northern Territory",ACT:"Australian Capital Territory"};
const LONG="The Completely Invented Upper Placeholder and Lower Lorem";
// `cols` and `rows` say how many suburbs each council is wide and deep. Councils are named from the south-west.
const layouts={
  NSW:{centre:[149.2,-32.2],step:[.05,.045],cols:[3,2,10],rows:[4,4],councils:["Ipsum","Dolor","Grand Example","Sit Amet","Consectetur","Notional Coast"]},
  VIC:{centre:world.centre,step:[.031,.024],middle:[8,4],cols:[4,4,4,4],rows:[3,3,3],councils:["Lorem Plains","Fableton","Knox","Oddment","Pretend Plains","Whitehorse","Maroondah","Yarra Ranges","Hypothetical Hills","Figment","Mockingbird",LONG]},
  QLD:{centre:[146.5,-22.4],step:[.09,.08],cols:[5,5],rows:[2,2,2],councils:["Tryout Downs","Whimsy","Madeup Tablelands","Storybook","Dummy Bay","Sketch River"]},
  SA:{centre:[138.9,-33.2],step:[.05,.045],cols:[4,4],rows:[2,3],councils:["Adipiscing","Elit Valley","Tempor","Incididunt"]},
  WA:{centre:[118,-30],step:[.12,.1],cols:[4,4],rows:[2,3],councils:["Labore","Magna Aliqua","Veniam","Far Sample"]},
  TAS:{centre:[146.6,-42.1],step:[.07,.055],cols:[3,3],rows:[3],councils:["Nostrud","Ullamco Bay"]},
  NT:{centre:[133,-19],step:[.4,.35],cols:[2,2],rows:[3],councils:["Nothing Recorded","Unincorporated NT"]},
  ACT:{centre:[149.08,-35.5],step:[.055,.05],cols:[4],rows:[4],councils:["Unincorporated ACT"]},
};
const first="Fable Pretend Example Sample Placeholder Lorem Ipsum Dolor Mocking Madeup Fiction Imagine Dummy Notional Sketch Tryout Whimsy Figment Storybook Hypothesis Untrue Invented Testing Stand-in".split(" ");
const second="Vale Hill Creek Park Flat Junction Heights Gully Plains Point Grove Bend Reach Rise Crossing Downs Springs Ridge Meadow Bay".split(" ");
export const words=text=>text.normalize("NFKD").replace(/[^\x00-\x7F]/g,"").toLowerCase().replaceAll("'","").replace(/[^a-z0-9]+/g," ").trim();
const slugOf=text=>words(text).replaceAll(" ","-");
const sum=list=>list.reduce((a,b)=>a+b,0),round=(n,places=0)=>+n.toFixed(places),clamp=(n,low,high)=>Math.min(high,Math.max(low,n));

/** Suburbs that stand for an awkward case, each at a slug of its own. All sit in Oddment unless a place is given. */
export const odd={
  nothing:["Nothing Known",0,0],noPrice:["No Price Yet",1,0],gaps:["Some Price History",2,0],oneYear:["One Year of Prices",3,0],
  empty:["Nobody Home",0,1],long:["The Very Long and Completely Invented Locality Name of Upper Placeholder Junction East",1,1],
  one:["One Neighbour",2,1],noBoundary:["No Boundary",3,1],high:["Extreme Highs",0,2],low:["Extreme Lows",1,2],
  partial:["Partly Zoned",2,2],twin:["Twinford",3,2],
  // [name, column and row in the council, state, council]
  twinToo:["Twinford",0,0,"NSW","Ipsum"],sameA:["Samename (Lorem Plains - Vic.)",0,0,"VIC","Lorem Plains"],sameB:["Samename (Figment - Vic.)",0,0,"VIC","Figment"],
  apostrophe:["O'Sample's Reach",1,0,"QLD","Whimsy"],postcodes:["Many Postcodes",1,1,"SA","Elit Valley"],
  big:["Pinfull Plains",1,1,"VIC","Mockingbird"],some:["Sampleton",2,1,"VIC","Mockingbird"],single:["One Address",3,1,"VIC","Mockingbird"],noLots:["No Lots Matched",0,1,"VIC","Mockingbird"],
};

function lines(count,middle,step,roll) {
  const wide=Array.from({length:count},(_,i)=>step*(1+.14*Math.abs(i-middle)**1.25)),list=[0];
  for (const w of wide) list.push(list.at(-1)+w);
  const zero=list[middle]+wide[middle]/2;
  return {wide,at:list.map(n=>n-zero),roll};
}

function grid(state) {
  const plan=layouts[state],roll=world.dice("grid "+state),columns=sum(plan.cols),deep=sum(plan.rows),[mx,my]=plan.middle ?? [Math.floor(columns/2),Math.floor(deep/2)];
  const x=lines(columns,mx,plan.step[0]),y=lines(deep,my,plan.step[1]),corners=new Map(),edges=new Map();
  for (let i=0;i<=columns;i++) for (let j=0;j<=deep;j++) corners.set(i+","+j,[
    plan.centre[0]+x.at[i]+roll.between(-.16,.16)*(x.wide[Math.min(i,columns-1)]),plan.centre[1]+y.at[j]+roll.between(-.16,.16)*(y.wide[Math.min(j,deep-1)])]);
  // A few bends between two corners, the same from either side.
  const edge=(a,b)=>{
    const key=a+" "+b;
    if (!edges.has(key)) {
      const [p,q]=[corners.get(a),corners.get(b)],bends=[.2,.4,.6,.8].map(t=>{const off=roll.between(-.05,.05);return [p[0]+(q[0]-p[0])*t+(q[1]-p[1])*off,p[1]+(q[1]-p[1])*t-(q[0]-p[0])*off];});
      edges.set(key,[p,...bends,q].map(point=>point.map(n=>round(n,6))));
    }
    return edges.get(key);
  };
  const cells=[],starts=list=>list.map((_,i)=>sum(list.slice(0,i))),block=(list,n)=>starts(list).findLastIndex(start=>start<=n);
  for (let j=0;j<deep;j++) for (let i=0;i<columns;i++) {
    const [a,b,c,d]=[i+","+j,(i+1)+","+j,(i+1)+","+(j+1),i+","+(j+1)],bx=block(plan.cols,i),by=block(plan.rows,j);
    const ring=[...edge(a,b).slice(0,-1),...edge(b,c).slice(0,-1),...edge(d,c).toReversed().slice(0,-1),...edge(a,d).toReversed().slice(0,-1)];
    cells.push({i,j,ring:[...ring,ring[0]],council:plan.councils[by*plan.cols.length+bx],within:[i-starts(plan.cols)[bx],j-starts(plan.rows)[by]],
      away:clamp(Math.hypot((i-mx)/Math.max(mx,columns-mx),(j-my)/Math.max(my,deep-my)),0,1),middle:i===mx && j===my});
  }
  return cells;
}
const area=ring=>Math.abs(sum(ring.slice(0,-1).map(([x,y],i)=>x*ring[i+1][1]-ring[i+1][0]*y))/2)*111.32*110.99*Math.cos(ring[0][1]*Math.PI/180);
const box=rings=>{const xs=rings.flat().map(p=>p[0]),ys=rings.flat().map(p=>p[1]);return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];};

const year=new Date().getFullYear();
/** Yearly to last year in Victoria, and quarterly to six months ago in South Australia. No other state publishes medians. */
function prices(state,start,roll) {
  const quarterly=state==="SA",periods=[];
  if (quarterly) {
    const now=new Date(),last=now.getFullYear()*4+Math.floor(now.getMonth()/3)-2;
    for (let q=last-27;q<=last;q++) periods.push(Math.floor(q/4)+["-03-31","-06-30","-09-30","-12-31"][q%4]);
  } else for (let y=year-11;y<year;y++) periods.push(y+"-12-31");
  let value=start;
  return periods.map(period=>{value*=1+roll.between(-.045,.105)/(quarterly ? 4 : 1);return [period,Math.round(value/500)*500];});
}
export function market(rows,state,preliminary=false) {
  const at=new Map(rows);
  return rows.map(([period,value],i)=>{
    const before=at.get(Number(period.slice(0,4))-1+period.slice(4));
    return {period,value,source:priceSource,licence:label,fetchedAt:world.daysAgo(20),frequency:state==="SA" ? "Q" : "A",preliminary:preliminary && i===rows.length-1,
      growth:before ? round(100*(value/before-1),2) : null};
  });
}
const shares=(roll,list,whole)=>{const parts=list.map(([,low,high])=>roll.between(low,high)),all=sum(parts);return Object.fromEntries(list.map(([key],i)=>[key,parts[i]/all*whole]));};

function measure(s,roll) {
  const {state,areaKm2,away}=s,town=1-away,dense=clamp((town**2.6*2300+3)*roll.between(.5,1.5),.5,6500),population=Math.round(clamp(dense*areaKm2,12,roll.between(9000,31000)));
  const crowd=population/areaKm2,urban=crowd>500,flats=urban ? roll.between(2,town>.75 ? 68 : 26) : roll.between(0,3),homes=Math.round(population/roll.between(2.1,2.9));
  const rich=roll.between(-1,1),tenure=shares(roll,[["rented",10,46],["mortgage",20,48],["outright",18,50],["other",2,6]],100),km=(near,far)=>round((near+(far-near)*away**1.6)*roll.between(.6,1.5),1);
  const count=per=>Math.round(population/per*roll.between(.3,1.5)),government=count(4200),catholic=count(12000),independent=count(15000),supermarkets=count(5200),score=round(clamp(8+town*70*roll.between(.6,1.25),0,100),1);
  s.character=roll.pick(urban ? ["leafy-suburban","leafy-suburban","inner-terraces","urban-skyline","parkland"] : ["bushland","leafy-suburban","parkland","coastal-beach"]);
  s.census={census_year:2021,sal_code:s.sal,sal_name:s.official,state_code:state,postcode:null,source:label,source_licence:label,fetched_at:world.daysAgo(60),population,dwelling_count:homes,
    median_age:roll.whole(27,58),median_weekly_hhd_income:roll.whole(900,2900)+Math.round(rich*200),median_weekly_per_income:roll.whole(480,1350),median_weekly_rent:roll.whole(190,640),median_monthly_mortgage:roll.whole(1100,2900),
    pct_rented:round(tenure.rented,1),pct_owned_mortgage:round(tenure.mortgage,1),pct_owned_outright:round(tenure.outright,1),pct_flat_apartment:round(flats,1),pct_separate_house:round(clamp(100-flats-roll.between(1,14),0,100),1),
    pct_couple_with_children:round(roll.between(14,54),1),pct_lone_person_household:round(roll.between(9,43),1),pct_born_overseas:round(roll.between(5,urban ? 52 : 20),1),pct_english_only:round(roll.between(urban ? 42 : 78,96),1),
    pct_low_personal_income:round(roll.between(18,45),1),pct_high_personal_income:round(roll.between(3,24),1),pct_bachelor_or_higher:round(clamp(22+rich*16+roll.between(-6,9),3,60),1),unemployment_rate:round(roll.between(1.4,11.5),1),labour_force_participation_rate:round(roll.between(44,76),1),
    ...Object.fromEntries(["ieo","ier","irsad","irsd"].flatMap(key=>{const level=clamp(Math.round(5.5+rich*4.5+roll.between(-1,1)),1,10);return [["seifa_"+key+"_decile_aus",level],["seifa_"+key+"_decile_state",level],["seifa_"+key+"_score",800+level*36]];}))};
  s.amenities={schoolsTotal:government+catholic+independent,schoolsGov:government,schoolsCatholic:catholic,schoolsIndependent:independent,schoolsPrimary:government+catholic,schoolsSecondary:independent,supermarketsTotal:supermarkets,colesCount:0,woolworthsCount:0,aldiCount:0,igaCount:supermarkets,
    pubsBars:count(2600),parksCount:count(420)+1,librariesCount:count(16000),hospitalsCount:count(40000),gpCount:count(2300),pharmacyCount:count(3900),nearestSupermarketKm:km(.4,17),nearestTrainKm:km(.6,46),nearestHospitalKm:km(2,48),nearestSecondaryKm:km(.7,24),
    distToCoastKm:round(roll.between(2,60)+(state==="NT" || state==="QLD" ? 320 : 0),1),amenityDensityScore:score};
  s.connectivity={tech:roll.pick(urban ? ["FTTP","FTTC","FTTN","HFC"] : ["Fixed Wireless","Satellite"]),score:roll.whole(urban ? 60 : 15,urban ? 98 : 55)};
  const low=roll.whole(2,urban ? 90 : 320),mid=low+roll.whole(4,60),coast=low<12;
  s.elevation={sampledCellCount:Math.round(areaKm2*900),elevationMinM:low,elevationMedianM:mid,elevationMaxM:mid+roll.whole(6,urban ? 80 : 420),landShareBelow1m:coast ? round(roll.between(0,3),2) : 0,landShareBelow2m:coast ? round(roll.between(3,6),2) : 0,landShareBelow5m:coast ? round(roll.between(6,34),2) : 0};
  const mapped=!["QLD","WA","NT"].includes(state),fire=state!=="NT";
  s.hazards={sampledCellCount:Math.round(areaKm2*900),waterObservedSharePct:round(roll.between(0,4),2),permanentWaterSharePct:round(roll.between(0,2.5),2),floodPlanningSharePct:mapped ? roll.chance(.25) ? 0 : round(roll.between(0,24)*roll.next(),2) : null,
    bushfireProneSharePct:fire ? round(clamp(urban ? roll.between(-10,45) : roll.between(35,112),0,100),2) : null,floodSource:mapped ? label+" · flood planning map" : null,bushfireSource:fire ? label+" · bushfire map" : null};
  const heritage={heritageItemCount:roll.whole(0,60),heritageSharePct:round(roll.next()**3*24,2),heritageSource:label+" · heritage map"},coverage=round(roll.between(96,100),2);
  const mix=shares(roll,urban ? [["res_low",30,62],["res_medium_high",2,flats>20 ? 40 : 9],["centre_mixed",1,12],["industrial",0,12],["open_space",4,18],["infrastructure",3,14],["conservation",0,6],["water",0,2]] :
    [["rural",35,82],["conservation",4,46],["res_low",1,14],["open_space",1,6],["infrastructure",1,6],["industrial",0,3],["other",0,5]],coverage);
  // Three states have no zones in addr, and one of those still has a heritage register.
  s.planning=mapped ? {licence:"CC-BY-4.0",dominantZoneFamily:Object.entries(mix).sort((a,b)=>b[1]-a[1])[0][0],zoneSharesPct:mix,zoningCoveragePct:coverage,zoningSource:label+" · zones",planningInstruments:["Made-up "+s.council+" Planning Scheme"],...heritage,
    ...(state==="NSW" && {nswHeightMappedPct:80,nswHeightMedianM:roll.pick([8.5,9,12]),nswHeightMaxM:36,nswFsrMappedPct:70,nswFsrMedian:roll.pick([.5,.6,1.2]),nswMinLotMappedPct:75,nswMinLotMedianM2:roll.pick([450,550,700]),nswResidentialSharePct:40})} :
    state==="QLD" ? {licence:"CC-BY-4.0",...heritage} : null;
  s.heat=state==="VIC" && urban ? {code:s.name,sourceId:s.sal,treePercent:round(roll.between(8,38),1),vegetationPercent:round(roll.between(35,72),1),excessC:round(roll.between(1,11),1)} : null;
  s.listings=roll.chance(.7) && population>800 || s.sal===world.place.sal ? {sal_code:s.sal,source:label,observed_listings:roll.whole(3,140),snapshot_date:world.daysAgo(9).slice(0,10)} : null;
  s.market=["VIC","SA"].includes(state) && population>400 ? market(prices(state,420000+town**2*520000+rich*110000,roll),state,state==="SA" && roll.chance(.3)) : [];
}

const none=object=>Object.fromEntries(Object.keys(object).map(key=>[key,null]));
const blank=s=>{const {census_year,sal_code,sal_name,state_code,source,source_licence,fetched_at}=s.census;s.census={...none(s.census),census_year,sal_code,sal_name,state_code,source,source_licence,fetched_at};};
/** What makes each awkward suburb awkward. */
const change={
  nothing(s) {blank(s);s.amenities=none(s.amenities);s.connectivity=none(s.connectivity);s.elevation={...none(s.elevation),sampledCellCount:0};s.hazards={...none(s.hazards),sampledCellCount:0};s.planning=s.heat=s.listings=null;s.market=[];s.postcodes=[];s.character="bushland";},
  noPrice(s) {s.market=[];s.listings=null;},
  gaps(s) {s.market=market([[year-12+"-12-31",310000],[year-11+"-12-31",325500],[year-7+"-12-31",402000],[year-4+"-12-31",455000],[year-3+"-12-31",448000]],"VIC");},
  oneYear(s) {s.market=market([[year-1+"-12-31",515000]],"VIC");},
  empty(s) {blank(s);Object.assign(s.census,{population:0,dwelling_count:0});s.market=[];s.listings=null;},
  one(s) {s.neighbours=s.neighbours.slice(0,1);},
  noBoundary(s) {s.noBoundary=true;},
  high(s) {
    Object.assign(s.census,{population:1234567,dwelling_count:654321,median_age:99,median_weekly_hhd_income:98765,median_weekly_per_income:54321,median_weekly_rent:12345,median_monthly_mortgage:87654,pct_rented:100,pct_owned_mortgage:0,pct_owned_outright:0,pct_flat_apartment:100,pct_separate_house:0,
      pct_couple_with_children:100,pct_lone_person_household:0,pct_bachelor_or_higher:100,unemployment_rate:100,labour_force_participation_rate:100,seifa_irsad_decile_aus:10});
    for (const key of Object.keys(s.amenities)) s.amenities[key]=key==="amenityDensityScore" ? 100 : key.endsWith("Km") ? 4321.5 : 9999;
    Object.assign(s.elevation,{elevationMinM:5,elevationMedianM:1650,elevationMaxM:2240,landShareBelow5m:100,landShareBelow2m:100,landShareBelow1m:100});
    Object.assign(s.hazards,{floodPlanningSharePct:100,bushfireProneSharePct:100,permanentWaterSharePct:100,waterObservedSharePct:100});
    s.planning={...s.planning,zoneSharesPct:{res_medium_high:100},dominantZoneFamily:"res_medium_high",zoningCoveragePct:100,heritageSharePct:100,heritageItemCount:98765};
    s.heat={code:s.name,sourceId:s.sal,treePercent:100,vegetationPercent:100,excessC:48.6};s.connectivity={tech:"FTTP",score:100};
    s.market=market([[year-3+"-12-31",1000],[year-2+"-12-31",9000000],[year-1+"-12-31",98765000]],"VIC");s.listings={...s.listings,sal_code:s.sal,source:label,snapshot_date:world.daysAgo(1).slice(0,10),observed_listings:987654};
  },
  low(s) {
    Object.assign(s.census,{population:1,dwelling_count:1,median_age:1,median_weekly_hhd_income:1,median_weekly_rent:0,pct_rented:.004,pct_owned_mortgage:0,pct_owned_outright:0,unemployment_rate:0,seifa_irsad_decile_aus:1});
    for (const key of Object.keys(s.amenities)) s.amenities[key]=key.endsWith("Km") ? .1 : 0;
    Object.assign(s.elevation,{elevationMinM:-14,elevationMedianM:-12,elevationMaxM:-12});
    Object.assign(s.hazards,{floodPlanningSharePct:.004,bushfireProneSharePct:99.996,permanentWaterSharePct:0});
    s.market=market([[year-2+"-12-31",250000],[year-1+"-12-31",1500]],"VIC");
  },
  partial(s) {s.planning={licence:"CC-BY-4.0",zoningCoveragePct:31.4,zoningSource:label+" · zones",planningInstruments:[]};s.census.pct_rented=s.census.pct_owned_mortgage=s.census.pct_owned_outright=null;s.census.seifa_irsad_decile_aus=null;s.heat=null;},
  postcodes(s) {s.postcodes=Array.from({length:14},(_,i)=>String(5900+i));},
};

function build() {
  const suburbs=[],councils=[];
  for (const [index,state] of states.entries()) {
    const digit=String(index+1),plan=layouts[state],roll=world.dice("suburbs "+state),cells=grid(state),at=new Map();
    for (const [n,name] of plan.councils.entries()) {
      const mine=cells.filter(c=>c.council===name),bounds=box(mine.map(c=>c.ring));
      councils.push({code:digit+(9001+n),name,displayName:name,kind:name.startsWith("Unincorporated") ? "unincorporated" : "council",state:names[state],stateCode:state,areaSqkm:round(sum(mine.map(c=>area(c.ring))),1),
        centroidLat:round((bounds[1]+bounds[3])/2,4),centroidLon:round((bounds[0]+bounds[2])/2,4),website:n%4===1 || name==="Nothing Recorded" ? undefined : "https://example.org/council/"+digit+n});
    }
    councils.push({code:digit+"9499",name:"No usual address",displayName:"No usual address",kind:"special",state:names[state],stateCode:state,areaSqkm:null,centroidLat:null,centroidLon:null});
    const chosen=Object.entries(odd).filter(([,[,,,where="VIC"]])=>where===state),used=new Set();
    let next=9001;
    for (const c of cells) {
      const special=chosen.find(([,[,i,j,,council="Oddment"]])=>council===c.council && c.within[0]===i && c.within[1]===j),home=state==="VIC" && c.middle;
      let official=home ? world.place.name : special?.[1][0];
      while (!official || used.has(official)) official=roll.pick(first)+" "+roll.pick(second);
      used.add(official);
      const short=official.replace(/\s+\([^()]+\)$/,""),sal=home ? world.place.sal : digit+next++,bounds=box([c.ring]);
      const s={sal,state,official,name:short,aliases:[...new Set([short,official])],slug:slugOf(short),council:c.council,away:c.away,odd:special?.[0],rings:[[c.ring]],bounds,
        lon:home ? world.centre[0] : round((bounds[0]+bounds[2])/2,5),lat:home ? world.centre[1] : round((bounds[1]+bounds[3])/2,5),areaKm2:round(area(c.ring),4),tolerance:.00001,fallback:roll.chance(.03),
        postcodes:home ? [world.place.postcode] : [String({NSW:2,VIC:3,QLD:4,SA:5,WA:6,TAS:7,NT:0,ACT:2}[state])+String(state==="ACT" ? 980+c.j : 900+c.j*8+Math.floor(c.i/2)).padStart(3,"0")]};
      if (roll.chance(.12) && !home) s.postcodes.push(s.postcodes[0].slice(0,3)+roll.whole(0,9));
      s.postcodes=[...new Set(s.postcodes)];
      at.set(c.i+","+c.j,s);suburbs.push(s);
    }
    for (const c of cells) {
      const s=at.get(c.i+","+c.j),beside=[[1,0],[-1,0],[0,1],[0,-1]].flatMap(([dx,dy])=>at.get((c.i+dx)+","+(c.j+dy)) ?? []);
      s.neighbours=beside.map(n=>n.sal).sort();
      // Some suburbs on a council's edge are shared with the one next door.
      const other=beside.find(n=>n.council!==s.council),code=name=>councils.find(k=>k.stateCode===state && k.name===name).code,share=other && !s.odd && s.sal!==world.place.sal && ![s,other].some(n=>n.council==="Nothing Recorded") && roll.chance(.3) ? round(roll.pick([.3,.62,.8,.97]),2) : 1;
      s.lga={lga:code(s.council),share,...(share<1 && {overlaps:[{lga:code(s.council),share},{lga:code(other.council),share:round(1-share,2)}]})};
      if (share<.5) s.lga={...s.lga,lga:code(other.council),share:round(1-share,2)};
    }
  }
  // An island on its own: two pieces, no neighbour, and the only suburb of its council.
  const [x,y]=[144.2,-40.6],piece=(dx,dy,r)=>{const ring=Array.from({length:14},(_,i)=>[round(x+dx+Math.cos(i/7*Math.PI)*r*(i%2 ? 1 : .8),6),round(y+dy+Math.sin(i/7*Math.PI)*r*.7,6)]);return [...ring,ring[0]];};
  const rings=[[piece(0,0,.09)],[piece(.16,.05,.02)]],size=round(sum(rings.map(([ring])=>area(ring))),4);
  councils.push({code:"69090",name:"Lone Island",displayName:"Lone Island",kind:"council",state:names.TAS,stateCode:"TAS",areaSqkm:round(size,1),centroidLat:y,centroidLon:x,website:"https://example.org/council/island"});
  suburbs.push({sal:"69090",state:"TAS",official:"Lone Island Town",name:"Lone Island Town",aliases:["Lone Island Town"],slug:"lone-island-town",council:"Lone Island",away:.9,rings,bounds:box(rings.flat()),lon:x,lat:y,areaKm2:size,tolerance:.00001,fallback:false,postcodes:["7990"],neighbours:[],lga:{lga:"69090",share:1}});
  // Two places in a state with the same name keep their official names, and the code goes in the address.
  const seen=new Map();
  for (const s of suburbs) seen.set(s.state+s.slug,(seen.get(s.state+s.slug) ?? 0)+1);
  for (const s of suburbs) if (seen.get(s.state+s.slug)>1) {s.name=s.official;s.slug+="-"+s.sal;}
  for (const s of suburbs) {
    measure(s,world.dice("suburb "+s.sal));
    if (s.council==="Nothing Recorded") {change.nothing(s);s.postcodes=["0999"];}
    change[s.odd]?.(s);
    s.info=councils.find(c=>c.code===s.lga.lga);
  }
  return {suburbs,councils};
}
let made;
export const country=()=>made ??= build();
/** An awkward suburb by its key in `odd`, or Mooroolbark. */
export const find=key=>country().suburbs.find(s=>key==="mooroolbark" ? s.sal===world.place.sal : s.odd===key);
export const inCouncil=name=>country().councils.find(c=>c.name===name);
