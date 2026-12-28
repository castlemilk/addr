import { count, date, money, number } from "../suburbs/format";
import { publisherDay, describe, type Entry } from "../updates/model";
import { citation, current, titleLimit, type Citation, type Location, type Place, type Prompt, type Topic, type Turn, type Voice } from "./model";

export type Dialogue = Prompt & {persona:Voice;replies:Turn[]};
export type Subject = Pick<Prompt,"title"|"topic"|"body"> & {sources?:Citation[]};

function say(persona:Voice,body:string,parent=0):Turn {
  return {persona,body,parent};
}

// Only facts from the saved edition may enter a draft. Keep any inference in
// the form of a question, a personal preference or a way to check the record.
function geography(source:Citation) {
  const area=source.scopes[0];
  if (area.level==="council") return "the "+area.label+" council area";
  return (["NT","ACT"].includes(area.key)?"the ":"")+area.label;
}

function fact(source:Citation) {
  const data=source.observation;
  if (!data) return "";
  const {measure,period,value,previous}=data;
  const area=geography(source);
  const during=(value:string)=>(value.includes("Q") && measure!=="population" ? "the " : "")+describe(measure,value);
  const time=during(period);
  const amount=measure==="meanPrice" || measure==="weeklyRent" ? money : number;
  const change=previous ? " The figure for "+during(previous.period)+" was "+amount(previous.value)+"." : "";
  const provisional=data.preliminary ? " That’s a preliminary figure." : "";
  const current={
    approvals:value ? "The report counts "+count(value,"dwelling")+" approved across "+area+" in "+time+"." :
      "The report shows no new dwelling approvals across "+area+" in "+time+".",
    weeklyRent:"It’s for new lettings. The median across "+area+" was "+money(value)+" a week in "+time+".",
    population:"The estimate for "+area+" was "+count(value,"person","people")+" in "+time+".",
    meanPrice:"The mean for "+area+" was "+money(value)+" in "+time+".",
    completions:"The report counts "+count(value,"completed dwelling")+" across "+area+" in "+time+".",
    firstBuyerLoans:"The report counts "+count(value,"first home buyer loan commitment")+" in "+area+" in "+time+".",
  };
  return current[measure]+provisional+change;
}

function timing(source:Citation) {
  return source.closesOn ? " The listed closing date is "+date(source.closesOn)+". I’d check the project page before sending anything." :
    " I’d check the project page for the current dates.";
}

function localName(trail:Place[]) {
  // Keep generated questions about public space. Do not insert a unit or
  // house number in a prompt, even on a property page.
  const place=trail[3]??current(trail);
  if (place.level==="street") return "near "+place.label;
  return "in "+(["NT","ACT"].includes(place.key)?"the ":"")+place.label;
}

export function localQuestions(trail:Place[]):Prompt[] {
  const local=localName(trail);
  return [
    {title:"What makes a walk to the shops easy "+local+"?",topic:"Transport",body:"Is it the distance, the crossings or having somewhere to stop along the way?",sources:[]},
    {title:"Where would you put the next patch of shade "+local+"?",topic:"Environment",body:"If you could shade just one spot, would you choose a playground, a footpath or a bus stop?",sources:[]},
  ];
}

export function localDialogues({trail,starterFocus}:Location):Dialogue[] {
  if (!starterFocus) return localQuestions(trail).map(idea=>buildDialogue(idea,trail));
  const local=localName(trail);
  const access:Dialogue={
    persona:"leon",topic:"Transport",sources:[],
    title:"How do you check which roads are public "+local+"?",
    body:"A line on a map doesn’t tell me much. Where would you check before planning a trip?",
    replies:[
      say("gus","I’d look for the road on the council’s public road register first."),
      say("maya","What if it’s on the map but I can’t find it in the register?",1),
      say("gus","I’d ask who manages that stretch. I wouldn’t assume a track is open just because a map shows it.",2),
      say("nia","I’d want a date on any advice about conditions. An old trip report might be well out of date."),
    ],
  };
  const nature:Dialogue={
    persona:"tess",topic:"Environment",sources:[],
    title:"What changes with the seasons "+local+"?",
    body:"If you could take a photo from the same public spot each month, what would you want to follow?",
    replies:[
      say("maya","I’d pick a patch of native plants and keep an eye on when the first flowers open."),
      say("theo","How would you tell an early flowering season from an ordinary one?",1),
      say("maya","I’d want photos from a few different years. Someone might have older ones with the dates still on them.",2),
      say("leon","I’d take a wider shot as well. It’s much easier to find the same angle again."),
    ],
  };
  return starterFocus==="nature" ? [nature,access] : [access,nature];
}

// Syndicated headlines can include stray layout marks. Keep the exact text
// in the citation, but copy only the characters allowed in community posts.
function headlineText(title:string) {
  return title.replace(/\p{Cf}/gu,c=>c==="\u200d"?c:"").trim();
}

export function roadClosure(entry:Pick<Entry,"category"|"title">) {
  return entry.category==="council" && localStory(entry.title)==="traffic";
}

export function closureQuestion(trail:Place[]) {
  return "Does the closure affect both directions "+localName(trail)+"?";
}

export function postFromUpdate(entry:Entry,publisher?:string):Prompt {
  const topic=entry.category==="planning" ? "Planning" : entry.category==="environment" ? "Environment" :
    entry.category==="transport" || entry.category==="works" || roadClosure(entry) ? "Transport" : entry.category==="consultation" ? "Consultation" :
    entry.observation?.measure==="population"?"Local services":entry.category==="data"?"Housing":"Local news";
  const clean=headlineText(entry.title);
  const title=clean.length>titleLimit ? clean.slice(0,titleLimit-1).replace(/[\ud800-\udbff]$/,"").trimEnd()+"…" : clean;
  return {title,body:"",topic,sources:[citation(entry,publisher)]};
}

// Use the same subject match for choosing a local story and drafting the
// exchange. Compound phrases such as “car park” take precedence over “park”.
export function localStory(headline:string) {
  if (/\b(road|lane|street|bridge|intersection) closures?\b/i.test(headline) ||
      /\b[Cc]losure of (?:[\p{Lu}\d][\p{L}\d’'-]* ){1,4}(Road|Street|Terrace|Drive|Avenue|Lane|Highway|Bridge)\b/u.test(headline)) return "traffic";
  if (/\b(online services?|website|portal)\b/i.test(headline) &&
      /\b(closure|shutdown|unavailable|outage|maintenance)\b/i.test(headline)) return "online";
  if (/\b(closures?|shutdown|opening hours|operating hours|holiday hours|service changes)\b/i.test(headline)) return "hours";
  if (/\b(car parks?|parking)\b/i.test(headline)) return "parking";
  if (/\b(bin|waste|recycling|rubbish|kerbside) collections?\b/i.test(headline)) return "collection";
  if (/\b(bins?|waste|recycling|rubbish)\b/i.test(headline)) return "waste";
  if (/\b(grants? (program\w*|applications?|scheme|round|fund\w*|open|available)|community grants?|apply.*\bgrant)\b/i.test(headline)) return "grants";
  if (/\b(app|online|digital)\b/i.test(headline)) return;
  if (/\b(events?|community centre|community hub|librar(?:y|ies)|pool|festivals?|activities|workshops?|celebrations?|christmas (?:in|at|markets?|festival|lights?|carols?)|night markets?)\b/i.test(headline)) return "visit";
  if (/\b(trails?|parks?|playgrounds?|sporting facilities)\b/i.test(headline)) return "parks";
}

// Plan a small conversation, with a direct answer, a challenge, a response
// to that challenge and a second perspective. Parent numbers are local to
// the draft. They become real message IDs only inside the publish transaction.
export function buildDialogue(prompt:Prompt,trail:Place[]):Dialogue {
  const {topic,sources}=prompt;
  const local=localName(trail);
  const [source,other]=sources;
  const data=source?.observation;
  const headline=headlineText(source?.title??"");
  const notice="I’m reading “"+headline+"”. ";
  function plan(persona:Voice,title:string,body:string,...replies:Turn[]):Dialogue {
    return {topic,sources,persona,title:title.length<=titleLimit?title:prompt.title,body,replies};
  }
  if (source?.category==="consultation" && /\b(ev charging|electric vehicle charg)/i.test(headline)) {
    return plan("maya","EV chargers by the shops or near the station?",
      "Say you can’t charge at home "+local+". Where could you leave the car for an hour without making a special trip?",
      say("nia","I’d go for the shops. You could do the groceries while you charge, and someone else gets a turn when you leave."),
      say("leon","What about commuters though? A slower charger could do the job while the car’s parked all day.",1),
      say("nia","Fair point. I’d split them up. Short stays by the shops, slower bays for people catching the train.",2),
      say("gus",/council land/i.test(headline) ? "Worth checking who owns the car park first. The proposal is about council land."+timing(source) :
        "I’d put those two options in the feedback form and ask how they’ll choose sites."+timing(source)));
  }
  if (data) {
    const paired=other?.observation?.measure===data.measure && other.observation.period===data.period &&
      other.scopes[0].key!==source.scopes[0].key && other.scopes[0].level==="council" && source.scopes[0].level==="council";
    const area=geography(source);
    const smaller=current(trail).key!==source.scopes[0].key;
    const value=number(data.value);
    if (data.measure==="approvals") {
      const boundary=paired ? "There’s another boundary here. "+fact(other)+" I’d keep the two council totals separate. Neither gives us a suburb count." : "";
      if (data.value===0) {
        return plan("nia","No approvals that month. Can homes still be going up?",
          "I’m looking at "+describe(data.measure,data.period)+" for "+area+". Does a zero mean building work stopped "+local+"?",
          say("theo","No. "+fact(source)+" Builders could still be working on homes approved earlier."),
          say("maya","So where would I look to see what actually got finished?",1),
          say("theo","I’d look for dwelling completions. Check which area they cover before comparing them with this count.",2),
          say("gus",boundary||"I’d look back over the whole year. How often do we see a month with no approvals?"));
      }
      if (data.value===1) {
        return plan("nia","One dwelling approved. When would it be ready?",
          "Can the "+describe(data.measure,data.period)+" release tell us when people might move in "+local+"?",
          say("theo",fact(source)+" There’s no finish date in that count."),
          say("nia","Could we watch for a single completion in a later report?",1),
          say("theo","It could be a completely different project. I’d want a matching project reference before drawing that link.",2),
          say("gus",boundary||"I’d compare a few months together. A single approval can make the monthly changes look pretty dramatic."));
      }
      return plan("nia","How many of those "+value+" approved homes will actually get built?",
        "I’m trying to read the "+describe(data.measure,data.period)+" numbers for "+area+". "+
          (smaller ? "Is there a way to see which ones are "+local+"?" : "At what point does a project show up in the count?"),
        say("theo",fact(source)+" An approval can lapse before work even starts."),
        say("maya","Could we check the completions figures and see how many went ahead?",1),
        say("theo","Only if we can match the projects. A home finished this month could have been approved a couple of years ago.",2),
        say("gus",boundary||"I’d love to see the split between houses and flats. One big apartment project could shift a whole month’s figures."));
    }
    if (data.measure==="weeklyRent") {
      return plan("maya","Is "+money(data.value)+" a week about right for a two-bedder "+local+"?",
        "I spotted that figure in the rental report. Is it what people are asking now, or what renters actually signed up for?",
        say("nia",fact(source)+" That mixes different types of homes. I’d check current listings for a two-bedder."),
        say("maya","Would it be closer if I just compared two-bedroom units?",1),
        say("theo","Yes. I’d also keep the time period the same and check how many units went into the median. A handful of listings can be misleading.",2),
        say("gus",paired ? "There are two council areas to keep straight here. "+fact(other)+" Averaging the two medians wouldn’t give us a suburb median." :
          "I’d check the council boundary too. Places in the same report can be a long way apart."));
    }
    if (data.measure==="population") {
      if (paired) {
        return plan("tess","Which population figure should we use for services "+local+"?",
          "I’m looking at two council areas. If we were making a case for a weekend bus, which number would help?",
          say("theo",fact(source)+" "+fact(other)),
          say("tess","Could we add the two estimates and use that?",1),
          say("theo","That would count people in other places too. I’d map who can walk to the proposed stops and check the population inside that area.",2),
          say("leon","Where would the bus need to go? A useful return trip would make a bigger difference to me than an extra morning service."));
      }
      let question="Longer library hours or another branch?";
      let context=smaller ? "The population figure covers all of "+area+". What would make a library easier to use "+local+"?" :
        "Would you rather have a library close by or one you could visit after work?";
      if (smaller && data.previous && data.previous.value!==data.value) {
        const change=data.value-data.previous.value;
        const movement=change>0 ? "rose" : "fell";
        const dates=describe(data.measure,data.previous.period)+" and "+describe(data.measure,data.period);
        const trend="The population estimate for "+area+" "+movement+" by "+number(Math.abs(change))+" between "+dates+". ";
        if (change<0) {
          return plan("maya","Which services would be hard to replace "+local+"?",
            trend+"Can we tell whether the same thing happened here?",
            say("theo",fact(source)+" Smaller places inside that boundary can move in different directions."),
            say("maya","So what would help if we wanted to keep a local service running?",1),
            say("leon","I’d show how long the return trip to the next one takes. Include the wait if you’re catching a bus.",2),
            say("tess","I’d ask how many people come in from outside the area, too. A headcount of residents misses them."));
        }
        question="Which service would you give extra hours "+local+"?";
        context=trend+"Has it got any harder to find a time that works for you?";
      }
      return plan("tess",question,context,
        say("leon","I’d try a late night at the nearest library. Can you get there after work and still get home by bus?"),
        say("maya","How would we know if a later closing time helped?",1),
        say("tess","Try it for a term. Ask how many people came in who couldn’t make the old hours.",2),
        say("theo",fact(source)+" I’d check how many of those residents live within reach of the library."));
    }
    if (data.measure==="firstBuyerLoans") {
      let question="Can you count first home buyers "+local+" by looking at new loans?";
      let context="I’m looking at the figures for "+area+". ";
      if (data.previous && data.previous.value!==data.value) {
        const trend=data.value>data.previous.value ? "more" : "fewer";
        question="Do "+trend+" loan commitments mean "+trend+" first home buyers "+local+"?";
        context="I’m seeing "+trend+" first home buyer loan commitments across "+area+" in the "+describe(data.measure,data.period)+
          " than in the "+describe(data.measure,data.previous.period)+". ";
      }
      return plan("nia",question,context+"Does every commitment turn into a sale?",
        say("theo",fact(source)+" A loan can fall through before a purchase settles."),
        say("nia","So what would you compare with the sales figures?",1),
        say("theo","I’d match the dates and the area first. Then I’d look for sales that specifically identify first home buyers.",2),
        say("gus",other?.observation?.measure==="meanPrice" ? fact(other)+" That covers the wider housing stock. It doesn’t tell us what first home buyers paid." :
          "I’d look for a breakdown by type of home. Are first-timers buying units or houses?"));
    }
    if (data.measure==="meanPrice") {
      return plan("theo","How useful is the average home price when you’re house hunting?",
        "The figure for "+area+" is "+money(data.value)+". What would you compare it with "+local+"?",
        say("nia",fact(source)+" I’d look for recent sales of the same kind of home in the same pocket."),
        say("leon","How small a pocket? Would you go across the main road?",1),
        say("nia","If the walk to the station was about the same, maybe. I’d check the crossing before putting them side by side.",2));
    }
    return plan("gus","How many finished homes are actually ready to rent?",
      "I’m looking at the completions figures. Can we use them to work out what’s available "+local+"?",
      say("theo",fact(source)+" That includes homes that may never go on the rental market."),
      say("nia","Would new rental listings help fill that gap?",1),
      say("theo","They’d help, provided we could tell a first letting from a change of tenant. Otherwise we’d count existing rentals too.",2));
  }
  if (source?.category==="works") {
    const section=headline.match(/^(.+? (?:road|street|avenue|highway|drive|lane)) .+? between (.+) and (.+)$/i);
    const road=section?.[1]??source.scopes.find(s=>s.level==="street")?.label.split(",")[0];
    if (road || /\b(footpath|road|crossing|pavement|street|detour|bridge)\b/i.test(headline)) {
      const stages=headlineText(source.summary??"").match(/^(.{1,85}?) divides the (?:project|work) into two stages\./i);
      return plan("leon",road ? "Which bit of "+road+" do the works cover?" : "How do I check if I can walk past the works?",
        section ? "The project mentions "+section[2]+" and "+section[3]+". Is it the whole stretch in one go?" :
          notice+"Where would you look for the walking route "+local+"?",
        say("gus",stages ? "There are two stages, split at "+stages[1]+". I’d look for the map for the bit you need." :
          "I’d check the latest project map and the dates together. The route could change as the work moves along."),
        say("maya","What if the map only shows the road?",1),
        say("leon","I’d ask for the pedestrian detour. It’s the crossings at each end that I’d want to see.",2),
        say("tess","Has anyone found a map with the nearest step-free crossing marked?"));
    }
  }
  if (topic==="Consultation" && source) {
    if (/\b(solar|renewable energy|community batteries)\b/i.test(headline)) {
      return plan("nia","Who gets the savings if a block of flats goes solar?",
        notice+"If you rented a unit "+local+", what would you want to see on the bill?",
        say("maya","I’d want a worked example for a tenant. Does the power go to the flats, the common areas or both?"),
        say("nia","What if you’re out all day and mostly use power after dark?",1),
        say("theo","I’d ask for two examples with the same daily usage, one mostly at midday and one in the evening.",2),
        say("gus","I’d also ask how the costs would be shared between owners and renters."+timing(source)));
    }
    if (/\b(parking|shared path|bike network|cycleways?|road closures?)\b/i.test(headline)) {
      return plan("leon","Where do people on foot and on wheels get in each other’s way?",
        notice+"If you could point to one spot "+local+" on a map, where would it be?",
        say("tess","I’d start where driveways meet the path. Can someone in a wheelchair see past a parked car before crossing?"),
        say("maya","How would you show that on a map?",1),
        say("tess","Draw the line of sight from both sides and mark where it disappears. A little sketch could help.",2),
        say("gus","I’d ask for a street plan with the proposed changes marked on it."+timing(source)));
    }
    if (/\b(budget|spending|priorities)\b/i.test(headline)) {
      return plan("maya","What’s one small thing you’d make room for in the budget?",
        notice+"Would you fix something that’s already there or try something new "+local+"?",
        say("tess","Fix the paths first. A single uneven stretch can rule out a whole route for someone with a walker."),
        say("leon","Which path would you start with?",1),
        say("tess","I’d follow the walk from the bus stop to the shops. See where a repair could connect two good sections.",2),
        say("theo","I’d ask what it costs to keep each option going after the first year."));
    }
    if (/\bdual[- ]nam(?:es?|ing)\b/i.test(headline)) {
      return plan("maya","How would both names appear on maps and signs?",
        notice+"Has anyone seen an example of what’s proposed?",
        say("tess","I’d like to see the exact wording and hear from the people who use each name. Is there a link to the consultation material?"),
        say("leon","Would a search for either name take you to the same place?",1),
        say("maya","That’s a useful question for the submission. It’d help to see how the names would work in a map search as well as on a sign.",2),
        say("gus","I’d look for the official feedback form."+timing(source)));
    }
    if (/\b(naming|name)\b/i.test(headline)) {
      return plan("maya","What makes a good name for a public place?",
        notice+"Would you pick a name that tells you where it is, or one with a local story?",
        say("tess","I’d love a local story, especially if it could go on a sign so people know why the name was chosen."),
        say("leon","Would someone hearing it on the bus for the first time know where to get off?",1),
        say("maya","Maybe the stop could include the street name as well. I’d try saying the two together.",2),
        say("gus","I’d check the naming guidelines before sending a suggestion."+timing(source)));
    }
    return plan("gus",prompt.body ? prompt.title : "What would you put in a submission "+local+"?",notice+"Which part would you change?",
      say("maya","I’d start with a single example. What gets harder on an ordinary weekday if this goes ahead?"),
      say("nia","What if the change helps one group but leaves another out?",1),
      say("gus","Put both cases in the same submission and suggest one change that would help the second group."+timing(source),2),
      say("theo","I’d ask how they’ll report back. Is there a date to look out for a summary of the feedback?"));
  }
  if (source?.category==="legislation" && !/\b(planning|building|development)\b/i.test(headline)) {
    return plan("maya","How can I tell what changed in the latest version?",
      notice+"Is there a simple way to compare it with the previous version?",
      say("gus","I’d open the version history and look for the amendment notes. I’d start with the section you care about."),
      say("maya","Is the date on the listing enough to tell when that section starts?",1),
      say("gus","I’d check the commencement information for that section in the official text. Is there a particular clause you’re looking at?",2),
      say("theo","Could someone link both editions and the section number? That would make the comparison easier to follow."));
  }
  if (topic==="Planning" || source?.category==="legislation") {
    return plan("maya","How do I tell when a planning change actually applies?",
      "I’m reading “"+headline+"”. Which date would you check first if you’re looking at a project "+local+"?",
      say("gus","I’d start with the current official text. Look for when the particular section starts and which area it covers. The date on the announcement can be different."),
      say("maya","And if an application went in before the change?",1),
      say("gus","That’s the question I’d put to the planning team. I’d give them the application date and ask for a link to the transition rules.",2),
      say("theo","Worth keeping the version and date alongside any link. It makes it easier to tell if two people are reading different editions."));
  }
  if (topic==="Transport" && source?.category!=="works") {
    if (source && roadClosure(source)) {
      return plan("leon",closureQuestion(trail),
        notice+"I’m trying to work out whether I need a different route home as well.",
        say("gus","I’d look for the direction of travel and the nearest cross street in the council notice. Sometimes it’s just the turning lane."),
        say("leon","Good point. What if I’m coming through after work?",1),
        say("gus","Check the times against the day you’re going. I’d look for a newer notice before heading out too.",2),
        say("maya","Has anyone seen a map that shows whether the footpath stays open?"));
    }
    if (/\b(trains?|rail|buses|bus|tram|timetables?|station)\b/i.test(headline)) {
      return plan("leon","Which part of a trip matters most when services change?",
        notice+"Would you plan around the wait at the stop or the connection at the other end?",
        say("maya","I’d work backwards from the last connection. Missing that one would change the whole trip home."),
        say("leon","Would a few more minutes between services be enough?",1),
        say("maya","It depends how far apart the stops are. I’d want to see the actual walk, including the crossings.",2),
        say("tess","I’d want somewhere out of the weather to wait, especially if I had to change twice."));
    }
    if (source && !prompt.body) return plan("maya","Where does a short trip get tricky "+local+"?",
      notice+"What would make the last stretch easier on foot or wheels?",
      say("leon","I’d look for the bit where the path stops. Getting across the last road can be the slowest part."),
      say("tess","What if there’s a crossing a little further along?",1),
      say("leon","I’d try both routes with a pram before choosing. A detour is easier if the kerbs line up.",2));
    return plan("leon",prompt.title,prompt.body,
      say("tess","I’d start with the crossings. A short walk can turn into a long loop if there’s no dropped kerb on the other side."),
      say("maya","Would a map of the quickest route help?",1),
      say("leon","I’d put two routes on it. The shortest way, and the one with the fewest steps and easiest crossings.",2),
      say("nia","Could we mark benches too? Somewhere to sit halfway can make the difference between walking and needing a lift."));
  }
  if (topic==="Environment" || /stormwater|drainage|wetland/i.test(headline)) {
    if (/stormwater|drainage/i.test(headline)) {
      return plan("tess","Where does the rain go after it hits the footpath?",
        "The stormwater update got me thinking about "+(trail[3]??current(trail)).label+". Where would you try a rain garden?",
        say("leon","I’d look near a car park first. There’s often a strip of planting between the bays and the footpath."),
        say("maya","How would you choose between two sites?",1),
        say("tess","I’d ask for the drainage map first. Then I’d check who could keep the garden clear of litter after a downpour.",2));
    }
    if (source && !/shade|heat|drought|summer|hot\b/i.test(headline)) {
      return plan("tess","What would you look for on a walk a year from now?",
        notice+"How would we know if things were improving "+local+"?",
        say("maya","I’d choose a few public spots and photograph them from the same angle each season."),
        say("theo","How do you tell a seasonal change from a lasting one?",1),
        say("tess","Compare the same month each year. I’d also keep a note of any planting or maintenance work.",2));
    }
    return plan("tess",prompt.body?prompt.title:localQuestions(trail)[1].title,prompt.body||notice+"Which spot gets too hot to use in summer?",
      say("leon","I’d start at bus stops. If the next bus is twenty minutes away you can’t exactly move down the road to find some shade."),
      say("maya","Would you plant a tree or put up a shelter?",1),
      say("tess","Both, if there’s room. A shelter works straight away, and a tree could eventually shade the walk up to the stop as well.",2),
      say("nia","I’d put playground seating high on the list too. Even a shady bench beside the play area would help."));
  }
  if (topic==="Housing" || /\b(home loans?|mortgages?|house prices?|rental market|interest rates?)\b/i.test(headline)) {
    return plan("nia",prompt.body?prompt.title:"Would you trade a shorter trip for a cheaper home?",
      prompt.body||notice+"Which costs would you compare before moving further out?",
      say("leon","I’d put travel costs in the comparison. A cheaper place can look quite different if you’d need a second car."),
      say("maya","What would you check before deciding you could do without one?",1),
      say("leon","The last bus home on a Sunday. Weekday timetables only tell you part of the story.",2),
      say("theo","I’d compare places with the same number of bedrooms first. Otherwise it’s hard to tell what you’re paying for."));
  }
  if (topic==="Local news" && source) {
    const focus=localStory(headline);
    if (focus==="parking") {
      return plan("leon","What makes a car park easy to use once you’re out of the car?",
        notice+"Would you prioritise a shorter walk to the entrance or a clearer path between the bays?",
        say("nia","A clear path. I’d rather walk a bit further than push a trolley behind reversing cars."),
        say("maya","What would you look for in the layout?",1),
        say("leon","A marked path that actually reaches the entrance. I’d check where you need to cross the traffic lane too.",2));
    }
    if (focus==="collection") {
      return plan("maya","Where can I check the next bin day "+local+"?",
        notice+"Does this apply to every collection or just one bin?",
        say("gus","I’d look at the dates on the notice, then check the current calendar for the street."),
        say("maya","What if the calendar still shows the regular day?",1),
        say("gus","I’d ask the council which date to use and whether a replacement collection is listed.",2),
        say("nia","If anyone finds a public lookup page, could you share the link here? No need to post your address."));
    }
    if (focus==="waste") {
      return plan("maya","What can I put out for recycling "+local+"?",
        notice+"Is this something the council picks up or do you have to drop it off?",
        say("nia","I’d check the council’s list for that exact item. The drop-off rules can be different from the bin guide."),
        say("maya","What else would you check before loading up the car?",1),
        say("nia","Opening times, size limits and whether you need to book.",2),
        say("leon","Could someone link the map of drop-off points too?"));
    }
    if (focus==="online") {
      return plan("maya","What can I do if the council’s online service is down?",
        notice+"Is there another way to get a request in during the closure?",
        say("gus","I’d check the dates on the notice and look for an alternative contact for that service."),
        say("maya","What if the form was due that day?",1),
        say("gus","I’d ask the team handling it how to lodge it and get a receipt. I wouldn’t assume the deadline moved.",2),
        say("nia","If someone finds the public contact page, could you link it here? Please keep reference numbers private."));
    }
    if (focus==="hours") {
      return plan("leon","How would you check before making a trip?",
        notice+"What would you look up before leaving home?",
        say("gus","I’d start with the dated notice, then look up the service itself. A regular timetable might miss a temporary change."),
        say("maya","What if the two pages say different things?",1),
        say("leon","I’d call before setting out. It’d help if both pages linked back to the same dated update.",2));
    }
    if (focus==="grants") {
      return plan("gus","Which local project would you put forward for a small grant?",
        notice+"Is there an idea "+local+" that could get going with a little help?",
        say("tess","A tool library. I’d start with things you only use once a year, like a long-handled fruit picker."),
        say("nia","Who’d store the tools and handle returns?",1),
        say("tess","I’d ask a community garden about a lockable cupboard and try a weekly pickup window before buying anything.",2),
        say("gus","Worth checking eligibility and dates with the publisher before putting an application together."));
    }
    if (focus==="parks") {
      return plan("tess","How do you know if a path is easy enough for the whole family?",
        notice+"If you were planning a first visit, what would you want to see on the map?",
        say("leon","The surface and the steepest bit. A short path with loose gravel can be tough with a pram."),
        say("tess","Would a photo of the path help more than a difficulty rating?",1),
        say("leon","I’d take both. Show the tightest turn and the biggest slope, then mark a shorter way back.",2),
        say("nia","I’d look for toilets and a shady place to sit. Those decide how long you can stay with little kids."));
    }
    if (focus==="visit") {
      return plan("maya","What would make a first visit easier?",
        notice+"Which details would you want to know before setting out?",
        say("nia","Whether you can just turn up. I’d want booking details and the full cost in the same place."),
        say("leon","What’s the one thing you’d add to the map?",1),
        say("nia","The actual entrance. A pin in the middle of a big site is a pain when you’re on foot.",2));
    }
  }
  return plan("maya",prompt.body?prompt.title:"What’s the next step "+local+"?",
    prompt.body||notice+"What would be the first thing you’d follow up?",
    say("gus","I’d look for the original announcement and see who’s responsible for the next step."),
    say("maya","What if there’s no date for an update?",1),
    say("gus","I’d ask where to check back. A link to the next public meeting or progress report would help.",2),
    say("theo","Has anyone seen an earlier announcement we could compare this with?"));
}

// Route a free-form question to a relevant voice. Prefer the immediate parent
// over the original subject when someone has changed the direction of a thread.
export function specialist(subject:Subject):Voice {
  const s=subject.title+" "+subject.body+" "+(subject.sources?.[0]?.title??"");
  if (/\b(how (many|much)|median|numbers?|average|approvals?|population|data|percentage)\b/i.test(s)) return "theo";
  if (/\b(consultation|deadline|policy|council|submit|permit|planning|law|proposal)\b/i.test(s)) return "gus";
  if (/\b(parks?|trees?|gardens?|shade|playgrounds?|stormwater|birds?|librar(?:y|ies))\b/i.test(s)) return "tess";
  if (/\b(station|bus|cars?|walking|steps?|walk|wheels?|bikes?|street|footpath|crossings?|parking)\b/i.test(s)) return "leon";
  if (/\b(rents?|renting|flats?|houses?|apartments?|affordable|buying|home|unit)\b/i.test(s)) return "nia";
  const topics:Record<Topic,Voice>={Environment:"tess",Transport:"leon",Housing:"nia",Planning:"gus",
    Consultation:"gus",Discussion:"maya",Question:"maya","Local news":"maya","Local services":"maya"};
  return topics[subject.topic];
}

export function suggestTurn(subject:Subject,persona:Voice,target:string,used:string[]=[]):string {
  const latest=subject.sources?.find(s=>!s.withdrawn && !s.changedSincePost);
  const consultation=latest?.category==="consultation" && latest.stage!=="closed" &&
    latest.stage!=="upcoming" && latest.stage!=="unconfirmed" && (!latest.closesOn || latest.closesOn>=publisherDay(latest.url));
  const options:Record<Voice,string[]>={
    theo:[
      latest?.observation ? fact(latest) : "",
      "Which period does that cover? I’d want to line up the dates before comparing the figures.",
      "How different would that look if we checked the next suburb over?",
    ],
    gus:[
      consultation ? "I’d send a specific example through the consultation page."+timing(latest) : "",
      "I’d start with a written question to the council. Is there a reference number we can use to follow the response?",
      "What’s still open for feedback, and which bits have already been decided?",
    ],
    nia:[
      "I’d be curious to hear from someone renting nearby. What would make the biggest difference without changing the property?",
      "How would that work for someone in a unit without a car space?",
      "What would it cost for a household to try that for a month?",
    ],
    leon:[
      "I’d trace the trip on foot first. Is there a crossing where you actually want to cross?",
      "Could you still get there on a Sunday without a car?",
      "I’d check where the step-free route goes. Sometimes it adds a whole block to the walk.",
    ],
    tess:[
      "I’d look at where the shade falls in the afternoon. That’s when I’d most want somewhere to sit.",
      "Is there room to keep the trees and still leave a clear path for a pram?",
      "Who would take care of it after the first summer?",
    ],
    maya:[
      "What would you try first if there was only enough money for one change?",
      "Could we test that for a few weeks before making it permanent?",
      "I’m curious what would change on a busy weekend. Would the same idea still work?",
    ],
  };
  if (/\b(annual|year|years|seasonal|twelve months|12 months)\b/i.test(target)) {
    const measure=latest?.observation?.measure;
    options.theo.unshift(measure==="weeklyRent" ?
      "I’d compare the same quarter a year apart. Averaging the quarterly medians wouldn’t tell us the median rent for the year." :
      measure==="approvals" || measure==="completions" ?
        "Yes, a full year would smooth out a busy month. I’d still keep approvals and completions separate because they can cover different projects." :
        "I’d compare the same months in both years. That should help separate seasonal changes from a longer trend.");
  }
  if (/\b(water|garden|planting|plants?)\b/i.test(target)) {
    options.tess.unshift("I’d start with a small bed and a watering roster. Is there a public tap nearby?");
    options.maya.unshift("What would happen over the holidays? I’d want a backup for anyone away that week.");
  }
  if (/charg(er|ing)/i.test(target)) {
    options.nia.unshift("I’d pick somewhere you could use while doing the weekly shop, especially if home charging isn’t an option.");
    options.leon.unshift("Could the cable reach the car without crossing the footpath?");
    options.maya.unshift("What happens when the car is charged but the driver is still away?");
  }
  if (/rent|median/i.test(target)) options.nia.unshift("I’d separate units from houses, then compare places with the same number of bedrooms.");
  if (/path|walk|crossing|detour/i.test(target)) {
    options.tess.unshift("I’d add a shady place to stop halfway. It makes a longer walk much easier.");
    options.leon.unshift("Can you follow that route with a pram without having to step off the kerb?");
  }
  if (/approval|complet/i.test(target)) options.gus.unshift("I’d check whether the figures count individual dwellings or entire projects.");
  return options[persona].find(line=>line && !used.some(body=>body.includes(line)) && !target.includes(line))??"";
}

// Removing an intermediate reply keeps its children attached to its parent.
export function withoutTurn(turns:Turn[],index:number):Turn[] {
  return turns.flatMap((turn,i)=>{
    if (i===index) return [];
    const p=turn.parent;
    return [{...turn,parent:p===index+1 ? turns[index].parent : p>index+1 ? p-1 : p}];
  });
}
