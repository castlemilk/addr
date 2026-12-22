import { withReader } from "../updates/database";
import { australian, eventDay, publisherDay, type Entry, type Update, type Updates } from "../updates/model";
import { entry, withdrawnLinks } from "../updates/read";
import { projectQuestion } from "../updates/local-projects";
import { coverage } from "../updates/scope";
import { closureQuestion, localStory, roadClosure } from "./dialogue";
import { citation, current, type Place, type Prompt, type Topic } from "./model";

const rank={property:0,street:1,suburb:2,council:3,state:4,country:5};
type Candidate=Entry & {age:number; stale:boolean};
type Purpose="draft"|"brief"|"week";

// Relays sometimes change publication dates or geography on their next
// import. Keep that history without announcing it as a change to the work.
function content(item:Update) {
  return JSON.stringify([item.title,item.summary,item.stage,item.closesOn,item.effectiveOn,item.observation,item.reference]);
}

// The brief can report a permit. Never draft a conversation about a permit
// or an individual property, even when another scope covers a wider area.
function recentAge(record:Entry,now:number,day:string,purpose:Purpose) {
  if (purpose==="draft" && (record.match==="permit" || record.scopes.some(scope=>scope.level==="property"))) return;
  if (/\b(alleged|allegations|accused|sentenced|assault|arrested|death|charges laid|victim|fatal|missing person|died|killed|obituary|condolences)\b/i.test(record.title)) return;
  // An alert and its all-clear can both be in the archive for months.
  // Leave the original notices available without drafting advice from either.
  if (/\b(alerts?|warnings?|boil[- ]water|watch and act|bushfire advice|total fire ban|safety recall)\b/i.test(record.title) ||
      /\b(evacuation (order|notice)|emergency (gas|water|power|closure|outage))\b/i.test(record.title)) return;
  if (record.withdrawn || record.stage==="withdrawn" || record.stage==="closed" || record.stage==="upcoming" || record.stage==="unconfirmed") return;
  const today=publisherDay(record.url,now);
  if (record.closesOn && record.closesOn<today) return;
  // An undated project may have been checked months before this installation.
  const dated=record.reviewedOn && !eventDay(record) ? record.reviewedOn : day;
  const age=(Date.parse(today)-Date.parse(dated))/86400000;
  if (purpose!=="draft" && !record.observation && !record.closesOn) {
    // Relative times belong to the publication date, not the return visit.
    if (age>0 && /\b(today|tonight|tomorrow|this (?:weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|outages?|low to no water supply)\b/i.test(record.title)) return;
    if (age>7 && record.category==="council" &&
      /\b(temporar(?:y|ily)|closed|outages?|disruptions?|pageant|roadworks update)\b/i.test(record.title)) return;
    if (record.title.length>160 && /Published (?:on )?\d|Tagged as:|Read (?:more|full article)/i.test(record.title)) return;
  }
  const angle=record.category==="council" || record.source==="act-directorates" ? localStory(record.title) : undefined;
  const shortNotice=angle==="traffic" || angle==="hours" || angle==="online" ||
    (angle==="collection" && /\bcollection delays?\b/i.test(record.title));
  // Keep checked long-running projects visible without re-dating a release.
  // A prepared question has a shorter life and never qualifies as an alert.
  const reviewAge=record.reviewedOn ? (Date.parse(today)-Date.parse(record.reviewedOn))/86400000 : Infinity;
  const project=reviewAge>=0 && (record.category==="works" || record.category==="planning") &&
    ((purpose==="brief" && reviewAge<30) || (reviewAge<7 && projectQuestion(record)));
  const limit=shortNotice ? 7 : project || record.closesOn || record.observation?.measure==="population" ? 400 :
    record.category==="legislation" ? 180 : record.category==="consultation" ? 45 : 120;
  if (age>=0 && age<=limit) return age;
}

export function draftable(trail:Place[],feed:Updates,now=Date.now()) {
  const places=new Set([...trail,...feed.councils].map(p=>p.key));
  const here=current(trail);
  return feed.results.filter(item=>item.scopes.some(scope=>places.has(scope.key) ||
    (here.level==="suburb" && scope.level==="street" && scope.key.startsWith(here.key+":"))) &&
    recentAge(item,now,eventDay(item)??publisherDay(item.url,item.firstSeen),"draft")!==undefined).map(item=>item.id);
}

// A state-wide consultation can be useful background, but on a suburb
// page put a closer story first. Within each area, lead with a dated
// consultation or current public announcement before slower series.
export function featured(prompts:Prompt[],trail:Place[]) {
  function distance(p:Prompt) {
    const area=p.sources[0].scopes[0];
    if (area.level==="street" && current(trail).level==="suburb") return rank.council;
    return rank[area.level];
  }
  function priority(p:Prompt) {
    if (p.sources[0].closesOn) return 0;
    if (p.topic==="Local news" || p.sources[0].category==="works") return 1;
    return 2;
  }
  return [...prompts].sort((a,b)=>distance(a)-distance(b) || priority(a)-priority(b)).slice(0,4);
}

// For questions about a place, start with evidence about that place. A
// nationwide feed can list every council but a national question should not
// be prompted by one council's notice or a particular property's permit.
export function recentRecords(place:Place,broader:string[],now:number,purpose:Purpose) {
  const today=australian.format(now);
  const since=australian.format(now-400*86400000);
  return withReader(db=>{
    if (!db) return;
    const rows=db.prepare(`SELECT i.*,s.name,s.manual,s.failure,s.success,s.credit,l.target AS matched
      FROM locations l JOIN items i ON i.id=l.item JOIN sources s ON s.id=i.source
      WHERE l.area=l.target AND l.target IN (SELECT value FROM json_each(?))
        AND i.day BETWEEN ? AND ?
      UNION ALL
      SELECT i.*,s.name,s.manual,s.failure,s.success,s.credit,l.target AS matched
      FROM locations l JOIN items i ON i.id=l.item JOIN sources s ON s.id=i.source
      WHERE l.area=? AND l.level='street' AND i.day BETWEEN ? AND ?
      ORDER BY day DESC,changed DESC,id`).all(JSON.stringify(broader),since,today,place.level==="suburb"?place.key:"",since,today);
    const items:(Candidate & {manual:boolean;checked:number|null;credit?:string;contentRevision:number;contentChanged:number})[]=[];
    const previous=purpose==="draft" ? undefined : db.prepare("SELECT document,changed FROM history WHERE item=? AND revision=?");
    const withdrawn=withdrawnLinks(db,rows.map(r=>String(r.url)));
    for (const row of rows) {
      const record=entry(row);
      const age=recentAge(record,now,String(row.day),purpose);
      if (age===undefined || withdrawn.has(record.url)) continue;
      let contentRevision=record.revision,contentChanged=record.changed;
      // A second import can follow a real change on the same day. Follow
      // identical versions back to the change readers actually need to see.
      if (previous && record.revision>1) {
        const value=content(record);
        while (contentRevision>1) {
          const prior=previous.get(record.id,contentRevision-1);
          if (!prior || content(JSON.parse(String(prior.document)))!==value) break;
          contentRevision--;
          contentChanged=Number(prior.changed);
        }
      }
      // Re-running an unchanged manual file does not verify the publisher.
      const reviewed=row.manual && record.reviewedOn;
      const checked=row.manual ? reviewed ? record.changed : contentChanged : row.success as number|null;
      const expired=reviewed ? reviewed>today || Date.parse(today)-Date.parse(reviewed)>=7*86400000
        : !checked || now-checked>(row.manual ? 7 : 1)*86400000;
      items.push({...record,age,publisher:record.publisher??String(row.name),
        manual:!!row.manual,checked,contentRevision,contentChanged,credit:row.credit ? String(row.credit) : undefined,
        stale:!!row.failure || !checked || checked>now || expired});
    }
    // Within the same level the brief prioritises known closing dates.
    // The topic builder keeps its original publication order.
    return items.sort((a,b)=>rank[a.scopes[0].level]-rank[b.scopes[0].level] ||
      (purpose==="brief" ? (a.closesOn??"9999").localeCompare(b.closesOn??"9999") : 0) || a.age-b.age);
  });
}

export function suggestions(trail:Place[],now=Date.now()) {
  const place=current(trail);
  const {broader,partial}=coverage([trail]);
  const all=recentRecords(place,broader,now,"draft")??[];
  const article=place.level==="state" && ["NT","ACT"].includes(place.key)?"the ":"";
  const local=trail[3] ? "near "+trail[3].label : "in "+article+place.label;
  const prompts:Prompt[]=[];
  const used=new Set<string>();
  let stale=false;
  const pick=(match:(item:Candidate)=>boolean)=>all.find(item=>!used.has(item.url) && match(item));
  function add(topic:Topic,lead:Candidate|undefined,title:string,body:string,related?:Candidate) {
    if (!lead || used.has(lead.url)) return;
    const sources=[lead];
    if (related && related.url!==lead.url && !used.has(related.url)) sources.push(related);
    for (const record of sources) {
      used.add(record.url);
      if (record.stale) stale=true;
    }
    prompts.push({topic,title,body,sources:sources.map(s=>citation(s))});
  }

  for (const item of all) {
    const question=!item.stale && projectQuestion(item);
    if (question) add(question.topic,item,question.title,question.body);
  }

  const consultation=pick(x=>x.category==="consultation" && !!x.closesOn) ??
    pick(x=>x.category==="consultation" && !/\b(competition|award|christmas)\b/i.test(x.title));
  if (consultation && /\b(ev charging|electric vehicle charg)/i.test(consultation.title)) {
    add("Consultation",consultation,"Where would public EV charging be most useful "+local+"?",
      "Which public car parks would work for a longer charging stop? What would keep footpaths and accessible spaces clear?");
  } else {
    add("Consultation",consultation,"What should this proposal take into account for people "+local+"?",
      "Which part would you keep, and what would you change? A local example would help explain why.");
  }

  const approvals=pick(x=>x.observation?.measure==="approvals" && x.age<=75);
  function adjacent(record:Candidate|undefined) {
    if (!partial.length || record?.scopes[0].level!=="council") return;
    return pick(x=>x.scopes[0].level==="council" && x.scopes[0].key!==record.scopes[0].key &&
      x.observation?.measure===record.observation?.measure && x.observation?.period===record.observation?.period);
  }
  const housing=pick(x=>!x.observation && x.category!=="consultation" && x.category!=="legislation" &&
    /\b(housing supply|homes? for|affordable homes?|rental supply|residential lot|planning permit process|new housing)\b/i.test(x.title));
  const completions=pick(x=>x.observation?.measure==="completions" && (!approvals || x.scopes[0].key===approvals.scopes[0].key));
  add("Housing",approvals??housing??completions,"What kinds of homes are missing "+local+"?",
    "Would smaller homes, family rentals or accessible housing make the biggest difference? Where would they fit alongside existing shops and transport?",
    partial.length ? adjacent(approvals) : approvals ? housing??completions : undefined);

  const works=pick(x=>x.category==="works" && rank[x.scopes[0].level]<=rank.council &&
    /\b(pavement|road|lane|street|footpath|intersection|bridge|crossing|repairs)\b/i.test(x.title) &&
    !/\b(completed|finished|reopens?|reopened|delivered)\b/i.test(x.title));
  if (works) {
    const street=works.scopes[0].level==="street" ? works.scopes[0].label.split(",")[0] : undefined;
    if (street && /\bpavement\b/i.test(works.title)) {
      add("Transport",works,"Where do you cross "+street+" on foot?",
        "Which crossing do you use to get to the bus, shops or school? What would make that trip easier during the works? Check the council notice for the section of road involved.");
    } else {
      add("Transport",works,street ? "How could people get around during the "+street+" works?" : "How might these works affect people "+local+"?",
        "Where might a detour, safer crossing or clearer signage help people walking, driving or using a mobility aid?");
    }
  }

  const park=pick(x=>x.category==="works" && /\b(reserve|playground|bike space)\b/i.test(x.title) &&
    rank[x.scopes[0].level]<=rank.suburb);
  add("Local services",park,"What would make it easier to get to the park "+local+"?",
    "Think about the trip from your nearest bus stop or the last street you cross. Where would a path, crossing or bike rack make a difference?");

  const rent=pick(x=>x.observation?.measure==="weeklyRent");
  if (rent) {
    add("Housing",rent,"What are renters finding "+local+"?",
      "How does the council-wide median compare with advertised rents for different types of homes? Please leave out names and exact addresses.",
      adjacent(rent));
  } else {
    const renters=pick(x=>/\b(renters?|tenants?|rental (bonds?|rights?|repairs?|market))\b/i.test(x.title));
    add("Housing",renters,"What would make renting easier "+local+"?",
      "Which information is hardest to find when renting? Please share useful resources without naming tenants, owners or agents.");
  }

  const population=pick(x=>x.observation?.measure==="population");
  add("Local services",population,"Which services should come first "+local+"?",
    "Think about libraries, childcare, recreation and health services. Where would more capacity or different opening hours help?",adjacent(population));

  const plan=pick(x=>x.category==="planning" && x.scopes[0].level==="suburb" && /\bplace plan\b/i.test(x.title));
  add("Planning",plan,"Which part of "+(trail[2]?.label??place.label)+" would you improve first?",
    "Think about a trip you make most weeks. Which public space, footpath or connection should the council consider in the plan, and why?");
  const planning=pick(x=>x.category==="legislation" && /\b(planning|housing|building|development|land|tenanc\w*)\b/i.test(x.title)) ??
    pick(x=>x.category==="planning" && x.match!=="permit");
  add("Planning",planning,"What questions does this raise for people "+local+"?",
    "Which parts of the announcement need more explanation? If you’ve found an official example, please share the link.");

  const price=pick(x=>x.observation?.measure==="meanPrice");
  const buyers=pick(x=>x.observation?.measure==="firstBuyerLoans");
  const finance=pick(x=>x.category==="news" && /\b(mortgage|home loans?|interest rates?|rba)\b/i.test(x.title));
  add("Housing",buyers??price??finance,buyers?"Which homes are within reach of first home buyers "+local+"?":"What are home buyers seeing "+local+"?",
    "How does the wider market compare with what you see at inspections? Which types of homes attract the most interest?",
    buyers ? price : undefined);

  const transport=pick(x=>x.category==="transport" || (x.category==="council" &&
    /\b(shared paths?|bus routes?|bike lanes?|pedestrians?|crossings?|cycleways?|public transport)\b/i.test(x.title)));
  add("Transport",transport,"Which connections would make travel easier "+local+"?",
    "Where is the hardest part of a journey on foot, by bike or on public transport? What small change would help?");

  const nature=pick(x=>x.category==="environment" || (x.category==="council" &&
    /\b(tree canopy|stormwater|biodiversity|wetlands?|street trees|parkland|revegetation)\b/i.test(x.title)));
  if (nature && /\b(heat|heatwaves?|hot|droughts?)\b/i.test(nature.title)) {
    add("Environment",nature,"Where would more shade help most "+local+"?",
      "Think of a route you walk in summer. Which bus stops, paths or playgrounds could use more trees or shelter?");
  } else {
    add("Environment",nature,"Which public spaces need more care "+local+"?",
      "What have you noticed in local parks, streets or waterways? What would you prioritise for the next improvement?");
  }

  const localNews=pick(x=>{
    if (x.category!=="council" && x.source!=="act-directorates") return false;
    if (/\b(violence|awards?|crime|injur\w*|tragedy|emergency|memorial|tribute|police|cancelled|refunds?)\b/i.test(x.title)) return false;
    return x.age<=30 && !!localStory(x.title);
  });
  if (localNews && roadClosure(localNews)) {
    add("Transport",localNews,closureQuestion(trail),
      "Which part of the road does the notice cover? A link to a current traffic map would help.");
  } else if (localNews && /\bhard rubbish\b/i.test(localNews.title)) {
    add("Local news",localNews,"What makes a hard rubbish collection tricky "+local+"?",
      "If you share a driveway or live in a unit, where can you leave bulky items without blocking the footpath? What would make booking a collection easier?");
  } else {
    add("Local news",localNews,"Who could benefit most from this local update?",
      "What would help more people "+local+" take part? Consider access, cost and information for first-time visitors.");
  }
  const rate=pick(x=>x.source==="cash-rate" && x.age<=70);
  add("Housing",rate??finance,"How are borrowing costs affecting housing choices "+local+"?",
    "Are buyers reconsidering location, home size or renovation plans? Please keep personal finances private.",rate ? finance : undefined);
  return {prompts,stale,partial:partial.map(c=>c.label)};
}
