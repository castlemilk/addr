// Local news: what councils and governments put out, as addr's updates archive holds it. Every notice, place and body is
// made up, every link goes to example.org, and nobody is named. Dates count back from today.
import { rmSync,writeFileSync } from "node:fs";
import path from "node:path";
import { buildSync } from "esbuild";
import { find,inCouncil,label,states } from "../lib/places.mjs";

export const about="local news and notices";
const day=86400000;
const LONG="Notice about the made-up upgrade of the invented shared path between the pretend library, the sample swimming pool, the placeholder primary school and the example railway station, including new lighting, seats, drinking water, shade trees, signs, crossings, kerb ramps, bicycle racks and somewhere to sit down after reading all of this headline to the very end";
const LETTERS="Wirtschaftlichkeitsuntersuchungsverfahrensvereinfachungsbekanntmachungsentwurf";

export async function build({data,root,run,world}) {
  const now=Date.now()-day/24,ago=n=>now-n*day,date=n=>new Intl.DateTimeFormat("en-CA",{timeZone:"Australia/Sydney",year:"numeric",month:"2-digit",day:"2-digit"}).format(ago(n));
  const lga=name=>"LGA:"+inCouncil(name).code,own=world.place.sal,street=n=>own+":"+world.streets[n],credit=label+". Copyright nobody {year}. Read {checked}.";
  let next=1;
  const url=name=>"https://example.org/mock-news/"+(name ?? "notice-"+next++),feeds=[];
  const add=(id,name,category,places,runs,rest={})=>feeds.push({source:{id,name:"Mock "+name,url:url(id),category,places,credit,...rest.source},manual:rest.manual,runs:runs.map(([when,items,more])=>({at:ago(when),items,...more}))});
  const say=(title,published,rest={})=>({title,url:url(),publishedOn:date(published),summary:"Made up for checking the page. It names no real place and nothing here is happening.",...rest});
  // The archive notes when it first saw each notice, so older ones are brought in by earlier imports.
  const dated=list=>{
    const groups=new Map();
    for (const item of list) {
      const n=Math.max(0,Math.floor((Date.parse(date(0))-Date.parse(item.publishedOn ?? item.registeredOn ?? item.issuedOn ?? date(0)))/day)),key=n<7 ? n : Math.floor(n/10)*10;
      groups.set(key,[...(groups.get(key) ?? []),item]);
    }
    return [...groups].sort((a,b)=>b[0]-a[0]);
  };

  // Mooroolbark's council: enough for many pages, and each kind of notice the brief and the weekly digest sort differently.
  const things=["Library","Swimming pool","Playground","Shared path","Skate park","Community garden","Netball court","Toy library","Tree planting","Footpath repairs","Kerb works","Drain cleaning"],verbs=["reopens after repairs","closes for a week","gets new lighting","asks for your ideas","starts next month","runs late"];
  const council=Array.from({length:74},(_,n)=>say(things[n%12]+" on "+["Mock","Sample","Lorem","Example"][n%4]+" Street "+verbs[n%6],n<8 ? n : 8+n*4,n%5===2 ? {summary:undefined} : {}));
  council.push(say(LONG,1),say("Bins?",2,{summary:undefined}),say(LETTERS+" für Straßenbäume",3),say("New homes planned beside the made-up station",2,{places:[own],match:"headline"}),
    say("Boil water alert lifted for part of the made-up district",3),say("A minute with the council: season’s greetings",4),{title:"Notice with no date from its publisher",url:url()});
  add("mock-maroondah-council","Maroondah council newsroom","council",[lga("Maroondah")],[...dated(council),[0,[]]]);

  // Consultations at each stage.
  add("mock-maroondah-consultations","Maroondah consultations","consultation",[lga("Maroondah")],[[5,[
    say("Have your say on a made-up reserve plan",5,{closesOn:date(-3),places:[own]}),say("Draft parking plan for the made-up centre",12,{closesOn:date(-24)}),say("Feedback on the pretend street tree list",40,{closesOn:date(9),stage:"closed"}),
    say("Consultation on the example pool opens soon",4,{stage:"upcoming"}),say("Survey about the sample library hours",9,{stage:"unconfirmed"})]],[0,[]]]);
  // Checked by hand. One is on a street, one names a project suburb, and one was changed twice after it came out.
  const path1=url("shared-path"),first={title:"Shared path planned on Mockingbird Parade",url:path1,summary:"The first version of a made-up notice.",publishedOn:date(30),places:[street(0)]};
  add("mock-maroondah-works","Maroondah works","works",[lga("Maroondah")],[[30,[first]],[12,[{...first,updatedOn:date(12),summary:"The second version. The made-up works move to next month."}]],
    [1,[{...first,title:"Shared path on Mockingbird Parade starts next week",updatedOn:date(1),reviewedOn:date(1),summary:"The third version. Crews start at the pretend library end."},
      {title:"Road resurfacing on Sample Street",url:url(),reviewedOn:date(1),places:[street(1)],summary:"No date from the council. addr checked the made-up page."},
      {title:"Playground renewal in Mooroolbark",url:url(),publishedOn:date(20),reviewedOn:date(1),places:[own],match:"project",summary:"A made-up project page lists this suburb."},
      {title:"Drainage works next month",url:url(),publishedOn:date(6),reviewedOn:date(1),effectiveOn:date(-25),summary:"Starts later, on a made-up date."}]]],{manual:true});
  // Permits, down to one home. A long list of places tests how many a notice shows.
  const homes=world.homes.filter(h=>h.kind==="house");
  add("mock-maroondah-permits","Maroondah planning register","planning",[lga("Maroondah")],[...dated([
    ...homes.slice(0,16).map((h,n)=>({title:["Two dwellings on a lot","Carport and fence","Removal of one tree","Change of use to a café"][n%4],url:url(),issuedOn:date(n*9+2),reference:"MOCK/"+(1000+n),places:[h.uuid],match:"permit"})),
    {title:"Rezoning proposed around the made-up station",url:url(),publishedOn:date(6),stage:"proposal",reference:"C999mock",places:world.streets.map((_,n)=>street(n)),summary:"One notice for eight invented streets."}]),[0,[]]]);

  // Housing figures: approvals and rents for councils, and national and state series.
  const month=n=>date(n*30.4+35).slice(0,7),quarter=n=>{const d=new Date(ago(n*91+100));return d.getUTCFullYear()+"-Q"+(Math.floor(d.getUTCMonth()/3)+1);},figure=(measure,period,value,before,place,rest={})=>({id:measure+place+period,title:"Made-up "+measure+" for "+period,url:url(measure+"-"+place.replace(":","-")+"-"+period),publishedOn:date(3),places:[place],observation:{measure,period,value,...(before && {previous:{period:before[0],value:before[1]}}),...rest}});
  const some=["Maroondah","Knox","Placeholder Ranges","Ipsum","Whimsy","Tempor"];
  add("mock-approvals","dwelling approvals","data",["AU"],[[3,[...some.map((name,n)=>figure("approvals",month(0),[34,0,1,212,18,7][n],[month(1),[41,3,1,180,18,0][n]],lga(name),{preliminary:n<2})),...["VIC","NSW","QLD","TAS"].map((s,n)=>figure("approvals",month(0),4100-n*900,[month(1),4000-n*850],s)),figure("approvals",month(0),14200,[month(1),13900],"AU")]],[0,[]]]);
  add("mock-rents","rent figures","data",["VIC"],[[3,some.slice(0,2).map((name,n)=>figure("weeklyRent",quarter(0),[520,488][n],[quarter(4),[495,500][n]],lga(name)))],[0,[]]]);
  add("mock-national","national statistics","data",["AU"],[[3,[figure("population",quarter(1),28123456,[quarter(5),27700000],"AU"),figure("meanPrice",quarter(1),987000,[quarter(2),981000],"AU",{preliminary:true}),figure("completions",quarter(1),43210,[quarter(5),44000],"AU"),figure("firstBuyerLoans",quarter(1),29876,undefined,"AU")]],[0,[]]]);

  // Each state's own news. The Northern Territory has none on purpose. Victoria has many, and one as old as the web.
  const kinds=["news","market","transport","environment","legislation","planning"],topics={news:"Made-up news for the state",market:"Pretend rental rules explained",transport:"Example bus route changes",environment:"Invented wetland gets a boardwalk",legislation:"Mock Planning Amendment Act",planning:"Placeholder housing plan released"};
  for (const [s,state] of states.filter(s=>s!=="NT").entries()) add("mock-news-"+state.toLowerCase(),state+" government newsroom","news",[state],[...dated(Array.from({length:state==="VIC" ? 40 : 4+s*2},(_,n)=>{
    const category=kinds[n%6];
    return say(topics[category]+", number "+(n+1),n*(state==="VIC" ? 3 : 11)+1,{category,...(category==="legislation" && {publishedOn:undefined,registeredOn:date(n*3+1),stage:["registered","enacted","compilation","withdrawn"][Math.floor(n/6)%4],reference:"No. "+(n+1)+" of a made-up year",...(n%2 && {effectiveOn:date(-60)})})});
  })),[0,[]]]);
  add("mock-archive","old notices","news",["VIC","NSW"],[[380,[{...say("The first made-up notice anyone kept",0),publishedOn:"1996-02-29"},{...say("A notice from another century",0),publishedOn:"1899-12-31",places:["NSW"]}]],[0,[]]]);
  add("mock-wire","national wire","news",["AU"],[...dated(Array.from({length:9},(_,n)=>say("Made-up national story, number "+(n+1),n*6))),[0,[]]]);

  // The same story from two publishers. One withdrew it.
  const shared=url("syndicated"),gone=url("withdrawn-story");
  add("mock-knox-council","Knox council newsroom","council",[lga("Knox")],[[2,[say("A made-up story that two publishers carry",2,{url:shared}),say("A made-up plan that was withdrawn",2,{url:gone})]],[0,[]]]);
  add("region-mock-east","eastern region relay","news",["VIC"],[[2,[say("A made-up story that two publishers carry",2,{url:shared,places:[lga("Maroondah")]}),say("A made-up plan that was withdrawn",3,{url:gone,category:"planning",stage:"withdrawn",places:[lga("Knox")]})]],[0,[]]]);

  // Sources in trouble: failing for days, never read, not read lately, and one that had to leave entries out.
  add("mock-figment-council","Figment council newsroom","council",[lga("Figment")],[[4,[say("Road works near the made-up bridge",4),say("New footpath for the pretend village",5)]],[1,[],{failure:"HTTP 503"}],[0,[],{failure:"HTTP 503"}]]);
  add("mock-storybook-council","Storybook council newsroom","council",[lga("Storybook")],[[0,[],{failure:"Refresh failed"}]]);
  add("mock-hills-council","Hypothetical Hills council newsroom","council",[lga("Hypothetical Hills")],[[3,[say("Library roof works begin at the made-up hall",3)]]]);
  add("mock-tempor-council","Tempor council newsroom","council",[lga("Tempor")],[[1,[say("Planning rules for sheds change on a made-up date",1)]],[0,[],{skipped:17}]]);
  // A quiet council: only old news.
  add("mock-dolor-council","Dolor council newsroom","council",[lga("Dolor")],[[200,[say("An old made-up notice about footpaths",200)]],[0,[]]]);
  // One suburb that several notices are about.
  add("mock-figment-works","Figment works","works",[lga("Figment")],[[2,Array.from({length:3},(_,n)=>say("Bridge works, stage "+(n+1)+" of a made-up three",2+n,{places:[find("sameB").sal]}))],[0,[]]]);

  for (const end of ["","-wal","-shm"]) rmSync(data("updates","updates.sqlite"+end),{force:true});
  const input=data("updates","mock-input.json"),program=data("updates","mock-import.mjs");
  writeFileSync(input,JSON.stringify(feeds));
  buildSync({entryPoints:[path.join(root,"scripts/mock/lib/news.ts")],bundle:true,platform:"node",format:"esm",packages:"external",outfile:program,logLevel:"error"});
  await run(process.execPath,["--no-warnings",program,input]);
  rmSync(input);rmSync(program);
}
