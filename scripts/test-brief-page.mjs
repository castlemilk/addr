// Renders the local brief and the weekly digest with made-up notices. Checks that every control keeps
// its place, that sun marks only an open closing date, and that a missing source says so.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const place=(key,label,level)=>({key,label,level});
const suburb=place("21755","Filltown","suburb"),state=place("VIC","Victoria","state"),council=place("LGA:1","Example","council");
const trail=[place("AU","Australia","country"),state,suburb],home=place("00000000-0000-4000-8000-000000000001","1 Example Street","property");
const member={name:"example-one",avatar:{animal:1,sky:2,accessory:0}};
const url="https://example.invalid/";
const item=(id,extra)=>({id,revision:1,url:url+id,title:"Notice "+id,category:"works",scopes:[council],publisher:"Example Council",firstSeen:"2026-01-02",checked:Date.parse("2026-01-03"),stale:false,...extra});
const thread={id:4,title:"Which side has the footpath?",place:suburb,author:member,replies:2,active:1,respondents:1,lastParticipation:1};
const brief={location:{trail,landscape:"21755",evidence:"/suburbs",description:"View suburb profile"},councils:[council],partial:false,
  facts:{residents:4000,dwellings:1500,houses:80,apartments:5,median:{price:600000,period:"2025"},sources:[{attribution:"Example source",url,licence:"CC BY",vintage:"2021"}]},
  highlights:{news:[item("open",{category:"consultation",publishedOn:"2026-01-02",closesOn:"2099-02-01"}),item("shut",{publishedOn:"2026-01-02",closesOn:"2020-02-01"}),item("plain",{publishedOn:"2026-01-05",summary:"Two weeks of works."})],
    housing:[item("homes",{observation:{measure:"approvals",period:"2025-10",value:38,previous:{period:"2025-09",value:25}}})]},
  conversations:[thread],question:{title:"What would you change?",source:"open",suburb}};

const show=await page("src/components/brief/LocalBrief.tsx");
const render=(data,{query="place=21755",saved=[]}={})=>{
  globalThis.pageQuery=query;
  globalThis.pageSaved=saved;
  return show({},url=>url.startsWith("/api/brief") ? data : undefined);
};
const full=render(brief);
for (const text of ["What’s changing in Filltown","Save suburb","View suburb profile","Weekly digest","Save in this browser to see","Last import","Local notices","All updates","Example council area",
  "Notice open","Closes ","Closed ","Published ","Two weeks of works.","Suggested question for","Review question and sources","Housing","13 more dwellings approved","$600,000","4,000 residents",
  "An approval doesn’t mean construction has started.","Community","1 other member","Sources and dates"]) assert(full.includes(text),"Keeps "+text);
assert(full.includes('id="brief-title"') && full.includes('aria-label="Reload local brief"'));
assert.equal(full.match(/data-act="true"/g).length,1,"Sun marks only the notice that can still be answered");
const review={at:Date.parse("2026-01-01"),versions:{suburb:"old",open:"1",shut:"1",plain:"1"}};
const back=render(brief,{saved:[{id:"21755",kind:"suburb",label:"Filltown VIC",review}]});
for (const text of [">Saved<","3 new or updated items","Mark reviewed",">New<",">Updated<","Open saved place"]) assert(back.includes(text),"Shows "+text);
assert(render({...brief,location:{...brief.location,trail:[...trail,place("21755:EXAMPLE STREET","Example Street","street")]}}).includes("What’s changing on Example Street"));
assert(render({...brief,location:{...brief.location,trail:[...trail,place("s","Example Street","street"),home]}}).includes("What’s changing at 1 Example Street"));
const gaps=render({...brief,facts:{sources:[]},highlights:undefined,conversations:undefined,question:undefined});
for (const text of ["Local notices and housing figures are unavailable","Couldn’t check local discussions","No Census figures available"]) assert(gaps.includes(text),"Says "+text);

const digest=await page("src/components/brief/WeeklyDigest.tsx");
const week=(data={})=>{
  Object.assign(globalThis,{pageQuery:"",pageToday:"2026-01-08",pageWeek:{places:[],weeks:[],pending:false,failed:0,reload(){},...data}});
  return digest({},()=>undefined);
};
const story=(id,kind,extra)=>({id,url:url+id,title:"Story "+id,scope:suburb,day:"2026-01-07",changed:2,kind,group:"projects",category:"works",publisher:"Example Council",...extra});
const saved=[{id:"21755",kind:"suburb",label:"Filltown VIC"}];
const news=week({places:saved,weeks:[{place:"21755",sal:"21755",landscape:"21755",today:"2026-01-08",start:"2026-01-01",threads:[],
  notices:[story("a","closing",{day:"2026-01-12"}),story("b","published",{scope:council,summary:"New path."})]}]});
for (const text of ["Weekly digest","2 Jan – 8 Jan 2026","1 local update · 1 council-wide.","Story a","Closes ","Published ","New path.","Show council-wide updates","Weekly alerts","Set up alerts","Saved places","Filltown VIC",
  "Manage saved places","Check again","The past seven days include"]) assert(news.includes(text),"Keeps "+text);
assert.equal(news.match(/data-act="true"/g).length,1);
assert(news.includes('data-week-kind="closing"') && news.includes('aria-label="Filter weekly digest"'));
assert(week().includes("Choose your first place") && week({places:saved,failed:1}).includes("Couldn’t check all sources"));
const moved=week({places:[...saved,{id:"x",kind:"address",label:"9 Gone Lane"}],gone:[{id:"x",kind:"address",label:"9 Gone Lane"}],weeks:[{place:"21755",sal:"21755",landscape:"21755",today:"2026-01-08",start:"2026-01-01",threads:[],notices:[story("a","published")]}]});
assert(moved.includes("9 Gone Lane is no longer in the register") && moved.includes("Remove it") && !moved.includes("Couldn’t check all sources"),"A home that left the register isn’t a failed check");
console.log("Verified the local brief and weekly digest: every control, one date for each story, and gaps that say so.");
