// Renders each community page with made-up members and places. Checks that every control keeps
// its place, and that a page with nothing on it says so.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const show=await page("src/components/community/Community.tsx");
const place=(key,label,level,landscape)=>({key,label,level,...(landscape && {landscape})});
const australia=place("AU","Australia","country"),state=place("VIC","Victoria","state"),suburb=place("21755","Filltown","suburb");
const street=place("21755:EXAMPLE STREET","Example Street","street");
const member=(name,persona)=>({name,avatar:{animal:1,sky:2,accessory:0},...(persona && {persona})});
const created=Date.now()-7200000;
const message={id:1,parent:null,author:member("example-one"),body:"Is it easy to walk along after rain?",created,edited:null,score:3,vote:0,own:false,reported:false,removed:null};
const post={...message,title:"Which side has the footpath?",topic:"Question",trail:[australia,state,suburb,street],replies:1,active:created,sourceCount:0};
const reply={...message,id:2,parent:1,author:member("example-two","theo"),body:"The north side, as far as the corner."};
const base=(trail,results,total=results.length)=>({me:null,following:[],unread:0,latestReply:0,children:{results,total},
  location:{trail,landscape:trail[2]?.key??trail.at(-1).key,evidence:"/suburbs",description:"View suburb profile"}});
const listing=(trail,children,extra)=>({...base(trail,children,40),mode:"listing",results:[post],more:true,...extra});
const render=(query,data)=>{
  globalThis.pageQuery=query;
  return show({},url=>url.startsWith("/api/community") ? data : undefined);
};

const home=render("",listing([australia],[state,place("NSW","New South Wales","state")]));
for (const text of ["<h1>Australia</h1>","New post","Follow","All posts","National only","Discussions","Updates","Topics","Which side has the footpath?","@example-one","1 reply","Page 1","Next",
  "Where this sits","Browse all 40 states and territories","Find another place","Community guidelines","Q&amp;A voices","Everyday questions","Sign in","Join","AI illustration"]) assert(home.includes(text),"Keeps "+text);
for (const label of ["Find a community","Refresh discussions","Sort posts","Search and filter posts","Upvote","Downvote","Copy link","Message options","Communities in Australia","Location path"])
  assert(home.includes('aria-label="'+label+'"'),"Keeps the control "+label);
assert(home.includes("/addr/community/landscapes/NSW.webp") && !home.includes("Local brief</a></div>"),"States have their prints");

const local=render("place=21755",listing([australia,state,suburb],[street]));
assert(local.includes("This suburb only") && local.includes("Browse all 40 streets") && !local.includes('aria-label="Communities in Filltown"'),"Streets stay in the list, as they have no prints");
assert.equal(local.match(/aria-current="location"/g).length,1);
assert(/aria-current="location"[^>]*>.*?Filltown<small>Suburb/.test(local),"The ladder marks where you are");
const empty=render("place=21755",listing([australia,state,suburb],[],{results:[],more:false}));
assert(empty.includes("Start the first discussion") && empty.includes("Browse suggested topics"));

const me={me:member("example-one"),following:[suburb],unread:2,latestReply:2};
const replies=render("view=replies",listing([australia],[state],{...me,results:[{...post,response:reply}],more:false}));
for (const text of ["<h1>Replies to me</h1>","Mark all read","Your places","My threads","2 new","replied to you","View reply","Places you follow"]) assert(replies.includes(text),"Keeps "+text);
assert(render("view=mine",listing([australia],[state],{...me,results:[],more:false})).includes("No threads yet"));
assert(render("view=following",listing([australia],[state],me)).includes("<h1>Following</h1>"));
const left=render("view=following",listing([australia],[state],{...me,following:[suburb,{...street,label:"9 Gone Lane",gone:true}]}));
assert(left.includes('aria-label="Unfollow 9 Gone Lane"') && left.match(/9 Gone Lane/g).length===2,"A place that left the register can still be unfollowed");
const past=render("place=21755&offset=90",listing([australia,state,suburb],[street],{results:[],more:false}));
assert(past.includes("No posts on this page") && past.includes("Back to page 1") && !past.includes("Clear filters"),"A page past the end leads back, and doesn’t blame filters");
const cut=render("",listing([australia],[state],{results:[{...post,body:"a".repeat(359)+"\u{1f600}"}]}));
assert(cut.includes("a</p>") && !/[\ud800-\udbff](?![\udc00-\udfff])/.test(cut),"Never shows half an emoji");

const day=render("place=21755:EXAMPLE+STREET",listing([australia,state,suburb,street],[],{results:[{...post,hour:7}],hours:[{hour:7,notes:2,id:1,title:"Quiet until the school bus",author:member("example-one")}]}));
for (const text of ["Example Street through the day","Quiet until the school bus","2 notes for this hour","Around 7 am","Say what 7 am is like","Only posts about 7 am"]) assert(day.includes(text),"Keeps "+text);
const silent=render("place=21755:EXAMPLE+STREET",listing([australia,state,suburb,street],[],{hours:[]}));
assert(silent.includes("What’s it like at 5 pm?") && silent.includes("Nobody has said yet"),"An empty hour says so");

// A thread only opens in the browser, where it reads the way back and the linked reply.
globalThis.window={history:{state:{}},location:{hash:""}};
const thread=render("thread=1",{...base([australia,state,suburb,street],[]),mode:"thread",post,comments:[reply],lastReplyId:2,more:false});
for (const text of ["<h1 dir=\"auto\">Which side has the footpath?</h1>","Persona by @example-two","Back to discussions","Write a reply…","1 reply"]) assert(thread.includes(text),"Keeps "+text);
assert(!thread.includes("co-hero"),"A thread has no masthead");
const links=render("thread=1",{...base([australia,state,suburb,street],[]),mode:"thread",post:{...post,body:"See https://example.org/Foo_(bar), (https://example.org/a). And https://example.org/b?"},comments:[],lastReplyId:0,more:false});
assert.deepEqual([...links.matchAll(/href="(https:\/\/example\.org[^"]*)"/g)].map(m=>m[1]),["https://example.org/Foo_(bar)","https://example.org/a","https://example.org/b"]);
const topics=render("view=topics",{...base([australia,state,suburb],[street]),mode:"topics",prompts:[],links:{},stale:false,partial:[]});
assert(topics.includes("No suggested topics yet") && topics.includes("About these questions"));
const feed={results:[],partial:[],councils:[],counts:{},total:0,offset:0,sources:[]};
assert(render("view=updates",{...base([australia,state,suburb],[street]),mode:"updates",feed,links:{},draftable:[]}).includes("No sources connected yet"));
console.log("Verified community: feeds, threads, personal pages, topics and updates, with every control and empty state.");
