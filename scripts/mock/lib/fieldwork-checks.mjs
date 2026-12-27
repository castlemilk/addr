// Fieldwork's property and suburb checks. Most check a reading addr gives for one of the made-up homes, so a check made
// here matches the home's own page. Where addr gives no such reading, and for the ones that must no longer match, the
// check is of an earlier made-up reading, which Fieldwork shows as changed since.
const mock="Mock source, made up",plain=homes=>homes.filter(h=>h.kind==="house" && h.id!==29790),crowd=homes=>plain(homes).slice(50,80);
/** The homes whose readings are checked below. */
export const checked=homes=>[homes.find(h=>h.id===29790),...plain(homes).slice(3,44),...crowd(homes)];

/** The home whose roof height is put right in both address registers. */
export const paired=homes=>plain(homes)[27];

export async function checks({world,work,records,suburbs,cited}) {
  const {homes,people,sha,place}=world,roll=world.dice("fieldwork checks"),{save,steps,review,name}=work,taken=new Set();
  const day=n=>{const d=new Date(Date.now()-n*864e5);return [d.getFullYear(),String(d.getMonth()+1).padStart(2,"0"),String(d.getDate()).padStart(2,"0")].join("-");};
  const house=plain(homes),example=homes.find(h=>h.id===29790);
  const bare=home=>({id:home.id,uuid:home.uuid,name:home.address,lon:home.point[0],lat:home.point[1]});
  const bind=(address,r)=>({uuid:address.uuid,address:address.name,center:[address.lon,address.lat],...Object.fromEntries(["key","dimension","subject","label","kind","unit","source","version","original","minimum","maximum","geometry"].filter(k=>r[k]!=null).map(k=>[k,r[k]]))});
  const earlier=(home,key,label,dimension,unit,original,more={})=>bind(bare(home),{key,dimension,subject:"Property",label,kind:"number",unit,source:mock+", an earlier reading",original:original==null ? undefined : String(original),minimum:0,version:sha("earlier "+home.uuid+key).slice(0,32),...more});
  /** One of a home's readings, by the first of these keys it has. `measured` asks for one with a value. */
  function reading(home,keys,measured) {
    const record=records.get(home.uuid),fits=r=>r && !taken.has(r.version) && (measured==null || (r.original!=null)===measured);
    const found=keys.map(key=>record?.readings.find(r=>(key instanceof RegExp ? key.test(r.key) : r.key===key) && fits(r))).find(Boolean);
    if (found) taken.add(found.version);
    return found && bind(record.address,found);
  }
  const some=(home,key="crowns",label="Tree crowns",dimension="trees",unit="",value=4,keys=[])=>reading(home,[...keys,"metric."+key,/^metric\./,/^roof\.(area|width|length)$/,/^saved\..*(area|roof)$/],true) ?? earlier(home,"metric."+key,label,dimension,unit,value);
  const seen=(home,key)=>reading(home,["observed."+key]) ?? earlier(home,"observed."+key,"Mock observation","ground","",null,{kind:"text",minimum:undefined});
  const near=(source,by=1.08)=>source.kind==="integer" ? String(Math.round(Number(source.original))+1) : source.kind==="number" ? String(+(Math.min(Number(source.original)*by+(Number(source.original) ? 0 : 1),source.maximum ?? Infinity)).toFixed(2)) : source.kind==="boolean" ? String(source.original!=="true") : "Mock answer";
  const item=(source,metadata,more={})=>({id:"fact-"+source.version,projectId:"property-data",adapter:"addr-fact",title:[source.address,source.subject,source.label].join(" · ").slice(0,290),source,status:"in_review",tags:[],notes:"",annotations:[],metadata,...more});
  const plan=(source,brief,owner,due)=>item(source,{action:"plan",share:false,observedOn:"",method:"",value:"",evidence:"",brief},{status:"unreviewed",tags:[owner && "owner:"+owner,due!=null && "due:"+day(due)].filter(Boolean)});
  const told=(source,action,more={})=>({action,value:action==="flag" ? "" : action==="confirm" ? source.original : near(source),method:"site",share:false,observedOn:day(6),evidence:"Mock evidence. Read off a made-up tape measure.",...more});
  const saw=(source,action,more={},rest={})=>item(source,told(source,action,more),rest);
  const [pat,robin,alex,sam,kit,,long]=people,owned=(who,due)=>({tags:["owner:"+who,...(due==null ? [] : ["due:"+day(due)])]});
  const approve={status:"approved"},decide=(notes)=>({status:"approved",notes});
  await work.project("property-data","Property data","Address readings and observations for human review.");

  // To measure.
  const visit=house[10];
  name("plan-today",await save(plan(seen(house[3],"street.kerb"),"Measure the kerb beside the driveway.",pat,0),5));
  name("plan-late",await save(plan(seen(house[3],"ground.pervious"),"Pace out the lawn.",robin,2),9));
  name("plan-tomorrow",await save(plan(seen(house[4],"buildings.levels"),"Count the storeys from the street.",alex,-1),2));
  name("plan-later",await save(plan(seen(house[4],"roofs.condition"),"A long mock brief about what to look for. ".repeat(34).trim(),long.slice(0,58),-20),2));
  name("plan-anyone",await save(plan(seen(house[5],"trees.trunk"),"",null,-6),2));
  name("plan-closed",await steps(plan(seen(house[5],"objects.panels"),"Count the panels.",sam,8),[[12,{}],[7,item=>save({...item,metadata:{...item.metadata,closed:true}},7)]]));
  // One home with a whole visit planned.
  for (const key of ["buildings.floor","buildings.threshold","roofs.condition","roofs.downpipes","trees.trunk","ground.pervious","ground.paving","street.kerb","street.condition","runoff.pit","utilities.sewer","heat.shade"]) await save(plan(seen(visit,key),"Part of one mock visit.",kit,-3),3);
  name("visit",{id:visit.uuid});

  // Waiting for a decision.
  const outline=home=>[{id:"seen",labelId:"",geometry:{type:"Polygon",coordinates:[home.house.ring]},notes:"Drawn on site, in this mock."}];
  name("review-corrected",await save(saw(some(house[11]),"correct",{share:true},{...owned(pat,-2),annotations:outline(house[11])}),1));
  name("review-first",await save(saw(seen(house[11],"elevation.level"),"correct",{value:"101.4",method:"survey"},owned(robin,-1)),1));
  name("review-confirmed",await save(saw(some(house[12]),"confirm",{share:true,method:"photo"},owned(alex)),2));
  name("review-flagged",await save(saw(some(house[12],"canopy","Canopy","trees","m²",61),"flag",{method:"other",evidence:"The figure can’t be right for a block this size, in this mock."},owned(sam,1)),2));
  name("review-yes-no",await save(saw(seen(house[13],"runoff.entry"),"correct",{value:"true",method:"record"},owned(kit)),2));
  name("review-long",await save(saw(seen(house[13],"ground.surface"),"correct",{value:"A mock surface described at far more length than the space for it. ".repeat(7).trim(),evidence:"Mock evidence that goes on and on. ".repeat(80).trim()},{notes:"A long mock note from a reviewer. ".repeat(120).trim(),...owned(long.slice(0,58),-4)}),2));
  const doubt=some(house[14]);
  name("review-doubted",await steps(saw(doubt,"correct",{value:String(Number(doubt.original)*3+1)},owned(pat,0)),[[4,{}],[3,review("rejected","Three times addr’s figure is far outside the other mock homes on this street.")],[3,review("approved","The evidence names a tape measure and a date.",{reviewer:"mock-second-assistant"})]]));
  const adjusted=seen(house[14],"buildings.threshold");
  name("review-moved-on",await steps(saw(adjusted,"correct",{value:"120"},owned(robin)),[[8,{}],[7,review("needs_adjustment","Say where on the doorstep this was measured.")],[6,review("uncertain","Still not clear where this was measured.")],[5,item=>save({...item,metadata:{...item.metadata,value:"135",evidence:"Mock evidence. Measured at the left of the doorstep."}},5)]]));
  name("review-cited",await save(saw(seen(house[15],"roofs.condition"),"correct",{value:"Sound",method:"photo",reference:{id:cited.id,projectId:cited.projectId,revision:cited.revision,title:cited.title}},owned(alex)),1));

  // Sent back, and answered.
  const back=(notes)=>item=>save({...item,notes,tags:[...item.tags,"review:sent-back"]},3);
  name("sent-back",await steps(saw(seen(house[16],"street.kerb"),"correct",{value:"140"},owned(sam,-1)),[[5,{}],[3,back("Say which side of the driveway this was.")]]));
  name("sent-back-answered",await steps(saw(seen(house[16],"ground.paving"),"correct",{value:"88"},owned(kit)),[[6,{}],[3,back("Does this include the path?")],[1,item=>save({...item,metadata:{...item.metadata,value:"97",evidence:"Mock evidence. Now with the path."}},1)]]));

  // Decided. A shared approval can replace addr's own figure, and shows on the home's page once it does.
  const approved=async (source,action,more,when=9,after=[])=>steps(saw(source,action,more,owned(roll.pick([pat,robin,alex,sam]))),[[when+2,{}],[when,decide("Checked against the mock evidence.")],...after]);
  const apply=(peer={})=>item=>save({...item,metadata:{...item.metadata,application:{approvedRevision:item.revision,...peer}}},4);
  name("approved-same",await approved(some(house[17]),"confirm",{share:true}));
  name("approved-ready",await approved(some(house[17],"canopy","Canopy","trees","m²",74),"correct",{share:true}));
  name("approved-first",await approved(seen(house[18],"objects.panels"),"correct",{share:true,value:"18"}));
  name("approved-private",await approved(some(house[18]),"correct",{}));
  name("in-use",await approved(some(house[19]),"correct",{share:true},9,[[4,apply()]]));
  name("in-use-record",await approved(seen(house[19],"roofs.downpipes"),"correct",{share:true,value:"6"},9,[[4,apply()]]));
  const peak=reading(house[20],["roof.height"],true);
  if (peak) name("in-use-roof",await approved(peak,"correct",{share:true,value:String(+(Number(peak.original)+.4).toFixed(2)),method:"survey"},9,[[4,apply()]]));
  const crown=reading(house[21],[/^trees\.[a-z0-9]+\.height$/],true);
  if (crown) name("in-use-tree",await approved(crown,"correct",{share:true,value:String(+(Number(crown.original)+1).toFixed(1))},9,[[4,apply()]]));
  // A height that both address registers show, so it is used on both.
  const shared=paired(homes),twin=records.get(shared.uuid)?.identity?.peer,other=twin && records.get(twin.uuid)?.readings.find(r=>r.key==="roof.height" && r.original!=null),both=other && reading(shared,["roof.height"],true);
  if (both) name("in-use-both",await approved(both,"correct",{share:true,value:String(+(Number(both.original)+.3).toFixed(2)),method:"survey"},9,[[4,apply({peerUuid:twin.uuid,peerVersion:other.version,groupId:records.get(shared.uuid).identity.groupId})]]));
  name("in-use-changed",await approved(earlier(house[22],"metric.width","Street frontage width","land","m",18),"correct",{share:true,value:"17.6"},40,[[30,apply()]]));
  name("in-use-both-changed",await approved(earlier(house[23],"roof.height","Peak height","roofs","m",5.2),"correct",{share:true,value:"5.6",method:"survey"},40,[[30,apply({peerUuid:"vicmap-addr-900000001",peerVersion:sha("peer").slice(0,32),groupId:sha("group").slice(0,32)})]]));
  name("rolled-back",await approved(some(house[24]),"correct",{share:true},14,[[10,apply()],[6,item=>{const {application,...rest}=item.metadata;void application;return save({...item,metadata:rest},6);}],[4,{status:"in_review"}]]));
  const no=async (home,key,value,when,notes)=>steps(saw(seen(home,key),"correct",{value},owned(pat)),[[when+1,{}],[when,{status:"rejected",notes}]]);
  name("rejected",await no(house[25],"roofs.downpipes","41",4,"Forty-one downpipes is a slip of the pen, in this mock."));
  name("rejected-long-ago",await no(house[25],"buildings.levels","9",35,"The house has one storey."));
  // Edited so often that the history doesn't fit on the page.
  let often=await save(saw(seen(house[26],"heat.temperature"),"correct",{value:"21.5"},owned(robin,-30)),45);
  for (let i=0;i<205;i++) often=await save({...often,tags:["owner:"+robin,"due:"+day(-30-(i%9))]},44-Math.floor(i/5));
  name("history-long",often);

  // Measured without seeing addr's figure, to test it.
  const targets=[["frontage","Frontage","land","m",18],["width","Street frontage width","land","m",18],["buildings","Buildings","buildings","m²",190],["strip","Nature strip","street","m²",40],["driveway","Driveway","ground","m²",38]];
  const blind=(home,[key,label,dimension,unit,value])=>reading(home,["metric."+key,"roof.area","roof.width","roof.length","roof.height","metric.lot","metric.crowns","metric.canopy"],true) ?? earlier(home,"metric."+key,label,dimension,unit,value);
  name("plan-blind",await save(plan(blind(house[28],targets[0]),"Tape the front boundary, corner to corner.",alex,-5),3));
  for (let i=0;i<14;i++) {
    const source=blind(house[30+i],targets[i%4]),start=saw(source,"correct",{independent:true,value:near(source,roll.between(.9,1.12)),method:i%3 ? "site" : "survey"},owned([pat,robin][i%2]));
    const done=i<10 ? approve : i===10 ? {status:"rejected",notes:"The tape was caught on the fence."} : {};
    name("blind-"+(i+1),await steps(start,[[20-i,{}],...(i===11 || i>11 ? [] : [[18-i,done]])]));
  }

  // The example home has a few of each, none of them shared, so its own page is left as it was.
  name("example-planned",await save(plan(seen(example,"trees.trunk"),"Measure the front tree.",pat,-4),2));
  name("example-review",await save(saw(seen(example,"ground.surface"),"correct",{value:"Couch grass"},owned(robin,-2)),1));
  name("example-approved",await approved(seen(example,"roofs.condition"),"correct",{value:"Sound"}));

  // Enough for a long queue: every state again, spread over the other homes.
  const fields=[["buildings.levels","1"],["roofs.downpipes","4"],["ground.surface","Gravel"],["ground.pervious","210"],["street.kerb","150"],["street.condition","Even"],["trees.trunk","34"],["runoff.inlet","Clear"]];
  for (const home of crowd(homes)) for (const [key,value] of fields) {
    const source=seen(home,key),who=roll.pick(people).slice(0,58),kind=roll.next(),when=roll.whole(3,50);
    if (kind<.22) await save(plan(source,"Mock round.",who,roll.whole(-40,-1)),when);
    else {
      const start=await save(saw(source,kind<.3 ? "flag" : "correct",kind<.3 ? {} : {value},owned(who)),when);
      if (kind>=.72 && kind<.9) await save({...start,...approve},when-1);
      else if (kind>=.9) await save({...start,status:"rejected",notes:"Mock reason."},when-2);
      else if (kind>=.68) await save({...start,notes:"Mock reason to look again.",tags:[...start.tags,"review:sent-back"]},when-2);
    }
  }

  // Suburb figures, against the release that is installed, and one from a release that has gone.
  await work.project("suburb-data","Suburb data","Private evidence by locality, field and release.");
  const old=sha("mock earlier suburb release"),lost={uuid:"sal-"+place.sal,release:old,address:place.name+", "+place.state,center:[...world.centre],key:"population",dimension:"census",label:"Population",subject:"SAL "+place.sal,kind:"integer",unit:"people",minimum:0,original:"23000",source:mock+", an earlier release",version:sha([old,"sal-"+place.sal,"population"].join("|")).slice(0,32)};
  const figure=(source,action,more={},rest={})=>({...item(source,{...told(source,action,more),method:"record"},rest),id:"suburb-"+source.version,projectId:"suburb-data",adapter:"addr-suburb"});
  name("suburb-changed",await steps(figure(lost,"confirm"),[[40,{}],[38,approve]]));
  const has=suburbs.filter(s=>s.original!=null),none=suburbs.filter(s=>s.original==null),used=new Set(),next=list=>{const s=list.find(x=>!used.has(x.version));if (s) used.add(s.version);return s;};
  const each=async (key,list,action,more,after=[])=>{const source=next(list);if (source) name(key,await steps(figure(source,action,action==="correct" && source.original==null ? {value:source.kind==="text" ? "Mock answer" : "12",...more} : more),[[8,{}],...after]));};
  await each("suburb-review",has,"correct",{});
  await each("suburb-confirmed",has,"confirm",{},[[6,approve]]);
  await each("suburb-flagged",has,"flag",{});
  await each("suburb-rejected",has,"correct",{},[[6,{status:"rejected",notes:"The mock source gives another year."}]]);
  await each("suburb-missing",none,"correct",{});
  for (let i=0;i<30;i++) await each("suburb-more-"+(i+1),has,i%3 ? "confirm" : "correct",{},i%2 ? [[5,approve]] : []);
}
