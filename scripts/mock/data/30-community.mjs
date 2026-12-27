// Community: people, threads, replies, votes, reports and places followed. addr makes the tables itself, so they always
// match the app. The rows are written straight in, because the app only lets one person post a few times a minute.
//
// To see the pages only a member sees, sign in as Pat_Example (busy), Robin_Sample (has a local writer that isn't
// running) or New_Neighbour (nothing yet). The password for each is "mock password".
import { createHash,scryptSync } from "node:crypto";
import { existsSync,rmSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";

export const about="community threads, replies and reports";
export const password="mock password";
const members=["Pat_Example","Robin_Sample","Alex_Placeholder","Sam_Madeup","Kit","Jo_Lorem","Bartholomew_Placeholder1","Io_","New_Neighbour"];
const crowd=130; // Enough other people for a score in three figures.

const long=`I’ve lived near this corner for a while now, and I’d like to write down everything I’ve noticed before I forget it. `+
`None of this is real: it is a long mock post, made to check that a long read is still comfortable.\n\n`+
Array.from({length:16},(_,i)=>`${i+1}. ${["The crossing feels short when you’re pushing a pram.","The big tree by the bus stop gives the only shade before noon.","Water sits on the low side of the road after a storm.",
  "The path stops at the driveway and starts again on the other side.","There’s a good view of the hills from the top of the rise.","Deliveries park across the bike lane most mornings.",
  "The street lights near the reserve come on late.","People cut the corner, so the grass there never grows back.","The bench faces the traffic instead of the park."][i%9]} `+
  `I’ve checked it on different days and at different hours, and it’s much the same each time. If you walk that way too, say whether it matches what you see, and what you’d change first.`).join("\n\n");

/** Threads that each stand for one state of the page. Higher numbers are newer. */
const threads=[
  {id:101,by:1,topic:"Discussion",title:"Everything I’ve noticed on one corner in a year of walking past it, written down so that somebody who knows more than I do can tell me what to do about it",body:long.slice(0,3990)+"\n\nThat’s it.",votes:41},
  {id:102,by:8,topic:"Question",title:"Bins?",body:"Thursday"},
  {id:103,by:3,topic:"Local services",title:"Does the mock library open on Sundays?",body:"The sign on the door has two different times on it."},
  {id:104,by:1,topic:"Transport",title:"What would make Mockingbird Parade easier to cross?",body:"One idea each, please. I’ll put them in a list.",votes:128,replies:260},
  {id:105,by:4,topic:"Discussion",title:"A post that a moderator hid",body:"Mock words that broke the rules.",hidden:true},
  {id:106,by:5,topic:"Housing",title:"A post its author deleted",body:"Gone.",deleted:true},
  {id:107,by:6,topic:"Local news",title:"Buy cheap mock watches here",body:"Best mock watches. Visit https://example.com/mock-watches today, today, today.",votes:-9},
  {id:108,by:3,topic:"Planning",title:"What do three sources say about the made-up hall?",body:"They don’t quite agree, so I’ve put them side by side.",sources:3},
  {id:109,by:2,topic:"Consultation",title:"Should the sample reserve get lights?",body:"",sources:1},
  {id:110,by:2,topic:"Environment",persona:"maya",title:"Where would you plant one more tree on Sample Street?",body:"It has to leave the footpath clear."},
  {id:111,by:4,topic:"Discussion",title:"School run, then nothing",body:"Ten busy minutes, and then you can hear the birds again.",hour:8},
  {id:112,by:5,topic:"Transport",title:"Parked cars at eight",body:"Both sides fill up by the school.",hour:8},
  {id:113,by:7,topic:"Discussion",title:"Low sun straight down Example Road",body:"Drive slowly heading west.",hour:17},
  {id:114,by:8,topic:"Discussion",title:"Possums",body:"Loud ones.",hour:23},
  {id:115,by:7,topic:"Question",title:"Words that don’t wrap",body:"Averylongwordwithnospacesinit".repeat(6)+"\n\nhttps://example.com/a/mock/address/that/is/much/longer/than/a/phone/is/wide?with=a-query&and=another-one-as-well\n\n<b>Tags stay as text</b> & so do \"quotes\".\n\n\u{1F426} \u{1F333}"},
  {id:116,by:1,topic:"Local news",title:"The mock bakery has moved (edited)",body:"It’s two doors along now. I got the number wrong the first time.",edited:true},
  {id:117,by:6,topic:"Planning",place:"home",title:"Is the side gate on the easement?",body:"Asking about the site, not the people in it."},
  {id:118,by:5,topic:"Transport",place:"street",title:"Speed on Sample Street",body:"It’s a short street, and people still hurry."},
  {id:119,by:3,topic:"Environment",place:"longStreet",title:"A thread on a street with a very long name",body:"The name has to wrap somewhere."},
  {id:120,by:4,topic:"Housing",place:"VIC",title:"A question for the whole state",body:"What would you ask first when you look at a home?"},
  {id:121,by:2,topic:"Discussion",place:"AU",title:"A question for the whole country",body:"What makes a street feel looked after?"},
  {id:122,by:2,topic:"Discussion",place:"NSW",title:"A question for another state",body:"Does your street have a name with a story?"},
  {id:123,by:3,topic:"Question",place:"unit",title:"Can a unit in a row have solar panels?",body:"Twelve homes share this pin."},
];
const topics=["Discussion","Question","Local news","Planning","Transport","Environment","Housing","Local services","Consultation"];
const starts=["Who looks after","What happened to","Has anyone else noticed","Can we talk about","Where should we put","How old is","Is it worth fixing","Who remembers"];
const things=["the bench by the shops","the big gum on the corner","the noticeboard","the crossing at the station","the puddle on Example Road","the mock playground","the path behind the reserve","the street library","the bus shelter","the dog water bowl"];
const says=["It changed last week, and I liked it better before.","I walk past it most days.","I’m new here, so sorry if this has come up already.","It’s a small thing, and it would make a difference.","I took a photo, but it doesn’t show much."];
const replies=["Yes, same here.","I hadn’t noticed until you said it.","No.","The council form took two minutes. Try that first.","It was like that when I moved in.","I’d start with paint. It’s cheap, and you can change it later.","Who would pay for that?",
  "There’s one just like it on Lorem Lane, and it works well.","Agreed","Only on weekends, from what I’ve seen. During the week it’s so quiet that you could have a picnic in the middle of the road, not that I would, and not that anyone should."];

/** Saved updates that a post could cite: real ones from the mock archive when it's there, or some of its own. */
function cited(root,world,place) {
  const file=path.join(root,"data/updates/updates.sqlite"),found=[];
  if (existsSync(file)) {
    const db=new DatabaseSync(file,{readOnly:true});
    const rows=db.prepare(`SELECT DISTINCT i.*,s.name FROM items i JOIN sources s ON s.id=i.source JOIN locations l ON l.item=i.id
      WHERE l.area IN (?,?,'AU') ORDER BY l.area=? DESC,i.id`).all(place.sal,place.state,place.sal);
    const document=row=>({...JSON.parse(String(row.document)),id:row.id,revision:row.revision,firstSeen:row.first_seen});
    const gone=rows.find(r=>JSON.parse(String(r.document)).stage==="withdrawn"),changed=rows.find(r=>r!==gone && r.revision>1),plain=rows.filter(r=>r!==gone && r!==changed);
    for (const row of [plain[0],changed,gone,plain[1],plain[2]]) if (row && found.length<4) {
      const d=document(row);
      found.push({...d,publisher:d.publisher ?? row.name,revision:row===changed ? d.revision-1 : d.revision});
    }
    db.close();
  }
  const day=n=>world.daysAgo(n).slice(0,10),scope={key:place.sal,label:place.name+", "+place.state,level:"suburb"};
  const own=[
    {title:"Mock notice: made-up hall, stage two",category:"planning",reference:"MOCK/0002",publishedOn:day(9),scopes:[scope],summary:"A notice that nobody published, made to check how a source looks."},
    {title:"Mock consultation: lights at the sample reserve",category:"consultation",closesOn:day(-20),publishedOn:day(5),scopes:[scope,{key:place.state,label:"Victoria",level:"state"},{key:"AU",label:"Australia",level:"country"}]},
    {title:"Mock figures: homes approved",category:"data",publishedOn:day(30),scopes:[{key:place.state,label:"Victoria",level:"state"}],observation:{measure:"approvals",period:day(60).slice(0,7),value:123,previous:{period:day(90).slice(0,7),value:111}}},
    {title:"Mock consultation that has closed",category:"consultation",closesOn:day(12),publishedOn:day(40),scopes:[scope]},
  ].map((s,i)=>({...s,id:world.sha("mock citation "+i).slice(0,32),revision:1,url:"https://example.com/mock-source/"+(i+1),publisher:"Mock source, made up",firstSeen:Date.parse(world.daysAgo(10))}));
  return [...found,...own].slice(0,Math.max(4,found.length));
}

export async function build({data,root,run,world,env}) {
  const file=data("community","community.sqlite"),folder=path.dirname(file);
  rmSync(folder,{recursive:true,force:true});
  await run(process.execPath,["--no-warnings","--input-type=module","-e","import {database} from './src/lib/community/storage.ts';database().close();"],{env:env({ADDR_COMMUNITY_DIR:folder})});
  const bundle={exports:{}};
  new Function("module","exports","require",buildSync({stdin:{contents:'export {streetLabel} from "./src/lib/suburbs/format";export {stateNames} from "./src/lib/suburbs/types";',resolveDir:root},platform:"node",format:"cjs",bundle:true,write:false}).outputFiles[0].text)(bundle,bundle.exports,createRequire(import.meta.url));
  const {streetLabel,stateNames}=bundle.exports,{place,homes,streets,dice,sha}=world,roll=dice("community");

  // Where a post belongs, from the country down, the way the app works it out from the suburb register.
  const country={key:"AU",label:"Australia",level:"country"},state=key=>[country,{key,label:stateNames[key],level:"state"}];
  const suburb=[...state(place.state),{key:place.sal,label:place.name,level:"suburb"}];
  const street=name=>[...suburb,{key:place.sal+":"+name,label:streetLabel(name),level:"street"}];
  const home=h=>[...street(h.street),{key:h.uuid,label:streetLabel([h.unit && "Unit "+h.unit,h.number,h.street].filter(Boolean).join(" ")),level:"property"}];
  const example=homes.find(h=>h.id===29790);
  const places={AU:[country],VIC:state("VIC"),NSW:state("NSW"),suburb,street:street(streets[1]),longStreet:street(streets[7]),home:home(example),unit:home(homes.find(h=>h.kind==="units"))};

  const db=new DatabaseSync(file),start=Date.parse(world.daysAgo(0));
  db.exec("PRAGMA foreign_keys=ON; BEGIN");
  const salt=sha("mock salt").slice(0,32),digest=scryptSync(password,salt,64,{N:32768,r:8,p:3,maxmem:64*1024*1024}).toString("hex");
  const join=db.prepare("INSERT INTO members(id,name,avatar,salt,digest,read_through) VALUES(?,?,?,?,?,0)");
  const names=[...members,...Array.from({length:crowd},(_,i)=>"Neighbour_"+String(i+1).padStart(3,"0"))];
  names.forEach((name,i)=>join.run(i+1,name,JSON.stringify({animal:i%8,sky:(i*3+i%5)%8,accessory:i%5}),salt,digest));
  // A session for each named member, so a check can read their pages without the form. The cookie is the plain word's digest.
  for (const [i,name] of members.entries()) db.prepare("INSERT INTO sessions VALUES(?,?,?)").run(createHash("sha256").update(session(sha,name)).digest("hex"),i+1,start+400*864e5);

  const add=db.prepare("INSERT INTO posts(id,member,nonce,place,trail,topic,title,body,created,edited,deleted,hidden,persona) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)");
  const area=db.prepare("INSERT INTO areas(place,thread) VALUES(?,?)"),vote=db.prepare("INSERT INTO votes VALUES(?,?,?)");
  const answer=db.prepare("INSERT INTO posts(id,member,nonce,thread,parent,body,created,edited,deleted,hidden,persona) VALUES(?,?,?,?,?,?,?,?,?,?,?)");
  const when=id=>start-(140-id)*7.3*36e5; // Later numbers are later posts.
  const score=(post,by,value)=>{for (let i=0,m=members.length+1;i<Math.abs(value);i++,m++) if (m!==by) vote.run(post,m,Math.sign(value));};
  let next=1001;
  const reply=(thread,by,body,at,more={})=>{answer.run(next,by,"mock-reply-"+next,thread,more.parent ?? thread,body,at,more.edited ?? null,more.deleted ?? null,more.hidden ?? null,more.persona ?? null);return next++;};

  // Older everyday posts, so the list runs to several pages.
  const quiet=["LOREM LANE"]; // One street with nothing said about it.
  const usual=Array.from({length:66},(_,i)=>{
    const at=i%6===5 ? street(roll.pick(streets.filter(s=>!quiet.includes(s)))) : suburb;
    return {id:i+1,by:1+i%8,topic:topics[i%9],trail:at,title:starts[i%8]+" "+things[(i*7)%10]+"?",body:roll.pick(says),votes:roll.whole(-2,24),some:i%4===3 ? 0 : roll.whole(1,6)};
  });
  for (const t of [...usual,...threads]) {
    const trail=t.trail ?? places[t.place ?? "suburb"],at=when(t.id),key=trail.at(-1).key,by=t.by;
    add.run(t.id,by,"mock-thread-"+t.id,key,JSON.stringify(trail),t.topic,t.deleted ? "" : t.title,t.deleted ? "" : t.body,at,t.edited ? at+4e6 : null,t.deleted ? at+9e6 : null,t.hidden ? at+9e6 : null,t.persona ?? null);
    for (const p of trail) area.run(p.key,t.id);
    if (t.votes) score(t.id,by,t.votes);
    if (t.hour!=null) db.prepare("INSERT INTO hours(thread,hour) VALUES(?,?)").run(t.id,t.hour);
    for (let i=0,last=t.id;i<(t.some ?? 0);i++) last=reply(t.id,1+(by+i)%8,roll.pick(replies),at+(i+1)*21e5,{parent:roll.chance(.4) ? last : t.id});
  }
  const after=(id,hours)=>when(id)+hours*36e5;
  // The post that was deleted still holds what others said.
  reply(106,3,"I’d keep the garden and change the fence.",after(106,1));
  reply(106,1,"Why was this taken down?",after(106,2),{parent:next-1});
  // One long thread: three pages, a branch ten deep, and messages that were removed, edited, hidden or reported.
  let deep=104;
  for (let i=0;i<260;i++) {
    const at=after(104,1+i*.05),by=2+i%7;
    if (i<10) deep=reply(104,by,i===9 ? "Ten replies deep. It should still be easy to see who this answers." : replies[i],at,{parent:deep});
    else if (i===10) reply(104,by,"",at,{deleted:at+5e5});
    else if (i===11) reply(104,by,"Still here, under a message its author deleted.",at,{parent:next-1});
    else if (i===12) reply(104,by,"Mock words that broke the rules.",at,{hidden:at+5e5});
    else if (i===13) reply(104,by,"Fixed a typo.",at,{edited:at+5e5});
    else if (i===14) reply(104,by,long.slice(0,1800),at);
    else if (i===15) reply(104,1,"Thanks, all. Keep them coming.",at,{parent:next-1});
    else {const id=reply(104,by,(i%9===0 ? "Paint. " : "")+replies[i%10],at,{parent:roll.chance(.35) ? next-1-roll.whole(0,3) : 104});if (i%11===0) score(id,by,roll.whole(1,30));}
  }
  // One person writing several voices, and somebody else joining in.
  reply(110,2,"I’d put it by the bus stop. That’s where people stand still.",after(110,.1),{persona:"tess"});
  reply(110,2,"Would it block the driver’s view?",after(110,.1),{persona:"leon",parent:next-1});
  reply(110,2,"Further back from the kerb, then. The shade still reaches.",after(110,.1),{persona:"tess",parent:next-1});
  reply(110,1,"Near number nine. There’s already a gap there.",after(110,5));
  reply(108,1,"The second one looks the most recent.",after(108,2));
  reply(116,2,"The number’s right now, thanks.",after(116,3));
  reply(117,2,"The plan of subdivision would show it.",after(117,2));
  const harsh=reply(118,6,"Mock insult, reported by two people.",after(118,1));
  const long2=reply(118,7,long.slice(0,3000),after(118,2));

  const sources=cited(root,world,place),cite=db.prepare("INSERT INTO citations VALUES(?,?,?,?,?,?)");
  const attach=(thread,list)=>list.forEach((s,i)=>cite.run(thread,i,s.id,s.url,s.revision,JSON.stringify(s)));
  attach(108,sources.slice(0,3));attach(109,sources.slice(3,4));

  const report=db.prepare("INSERT INTO reports VALUES(?,?,?,?,?)"),reasons=["Personal information","Harassment","Spam","Other"];
  for (let i=0;i<7;i++) report.run(107,10+i,"Spam",after(107,1+i),null);
  report.run(107,1,"Spam",after(107,9),null); // Pat sees this one as already reported.
  report.run(harsh,1,"Harassment",after(118,3),null);report.run(harsh,3,"Other",after(118,4),null);
  report.run(long2,4,"Personal information",after(118,5),null);
  for (let i=0;i<14;i++) report.run(3+i*4,20+i,reasons[i%4],after(3+i*4,30),null);
  report.run(105,3,"Harassment",after(105,1),after(105,2));report.run(101,4,"Other",after(101,1),after(101,3));

  const follow=db.prepare("INSERT INTO follows VALUES(?,?,?,?)");
  const label=trail=>{const p=trail.at(-1);return p.level==="suburb" ? p.label+", "+trail[1].key : p.level==="street" || p.level==="property" ? p.label+", "+trail[2].label+" "+trail[1].key : p.label;};
  for (const key of ["suburb","street","longStreet","home","VIC"]) {const trail=places[key];follow.run(1,trail.at(-1).key,label(trail),trail.at(-1).level);}
  follow.run(1,world.uuid("a home that left the register"),"9 Gone Lane, Mooroolbark VIC","property");
  follow.run(2,place.sal,label(suburb),"suburb");
  db.exec("COMMIT; PRAGMA wal_checkpoint(TRUNCATE)");db.close();

  // What a writing model leaves behind when it stops: the button shows, and pressing it says the writer isn't ready.
  if (process.platform!=="win32") await run(path.join(root,"scripts/ml/.venv/bin/python"),["-c","import os,socket,sys;os.chdir(sys.argv[1]);socket.socket(socket.AF_UNIX).bind('voices-2.sock')",folder]);
}
/** The cookie value of a member's saved session: addr_community=<this>. */
export const session=(sha,name)=>sha("mock session "+name);
