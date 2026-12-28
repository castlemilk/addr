// Fieldwork: the Today, Readings, Photos, Corrections, People, Exports, addr, Data gaps and Reported posts pages.
// Its pages are drawn in the browser from Fieldwork's own service, so the page as served is the same for all of them.
import { link,service } from "../lib/fieldwork.mjs";
import { homes,place } from "../world.mjs";

const needs="data/fieldwork-local",served=["Opening Fieldwork"],api=file=>service("/api/v1/"+file),has=(path,...words)=>({path,status:200,has:words});
const house=homes.filter(h=>h.kind==="house" && h.id!==29790),example=homes.find(h=>h.id===29790),at=home=>home.address.split(",")[0].toLowerCase().replace(/(^|\s)[a-z]/g,letter=>letter.toUpperCase());
const page=(name,query,state,reads,seen,more={})=>({name:"Fieldwork, "+name,path:"/annotations"+query,state,needs,text:served,reads,seen,...more});
/** One reading in the list, with the check open beside it. */
// `beside` is what only the column on the right says. A phone has no room for it and folds the same history and notes away under the check.
const check=(name,key,state,seen,read=[],beside=[],act=[{press:"Revision history",seen:"r1 ·"}])=>page("reading "+name,"?properties=1&check="+link(key),state,[has(api("items/"+link(key)),'"adapter":"addr-fact"',...read)],["All readings","History",...seen,...beside],
  beside.length ? {phone:{seen:["All readings",...seen],act}} : {});
const book=(name,home,query,state,seen,read=[],more={})=>page("address "+name,"?properties=1&addressUuid="+home.uuid+query,state,[has("/api/v1/properties/"+home.uuid+"/record?limit=5",home.address),...read],[at(home),"Plan visit",...seen],more);
const photo=(name,project,key,state,seen,read=[],more={})=>page("photos, "+name,"?project="+project+"&item="+link(key),state,[has(api("items/"+link(key)),...read)],seen,more);
/** On a phone the list of items and the inspector each open over the picture. */
const drawer=(name,seen,first,...act)=>({phone:{seen:[...seen,name],act:[{press:name,seen:first},...act]}}),items=(...rest)=>drawer("Open item queue",...rest),inspector=(...rest)=>drawer("Open inspector",...rest);
const street="mock-1-street",scenes="mock-3-scenes",queue="mock-4-scenes-review",report="mock-5-report",many="mock-7-many";
const list=(project,...words)=>has(api("items?projectId="+project+"&limit=5"),...words),gap=(query,...words)=>has("/api/v1/quality?limit=5&"+query,...words);

export default [
  page("Today","","full",[list("property-data","addr-fact")],["To measure","Waiting for a decision","2 days late","Due today","An assistant’s second look disagrees","Changed lately","Photo projects"],{act:[{press:"Night colours",seen:"Day colours"}],phone:{act:[{press:"More",seen:"Night colours"},{press:"Night colours",seen:"Day colours"}]}}),
  page("Today by its own address","?view=today","full",[list("property-data","addr-fact")],["To measure","Waiting for a decision"],{act:[{press:'[data-group="decide"] .fa-more',seen:"See the rest in Readings"}]}),
  page("an address that isn’t a page","?view=nothing-here","error",[list("property-data","addr-fact")],["Waiting for a decision"]),

  // Readings: the list, then one check in every state.
  page("every reading","?properties=1","large",[has(api("items?projectId=property-data&limit=250"),'"nextCursor":"fact-')],["Readings","Review queue","Sent back","Flagged","Show more"],
    {act:[{press:"Addresses",seen:"Next follow-up"},{press:"Check sources",seen:"Sources checked"}],phone:{act:[{press:"Addresses",seen:"Check sources"},{press:"Check sources",seen:"Sources checked"}]}}),
  check("due today","plan-today","full",["Record observation","Pat Example"],["Measure the kerb"],["Handed out"]),
  check("two days late","plan-late","full",["Record observation","Robin Sample"],["Pace out the lawn"]),
  check("due tomorrow","plan-tomorrow","full",["Record observation"]),
  check("planned, with a long brief and a long name","plan-later","long",["A long mock brief","Bartholomew"]),
  check("planned, with nobody’s name","plan-anyone","partial",["Unassigned"]),
  check("planned, then closed","plan-closed","empty",["Plan closed"]),
  check("corrected, with a drawing","review-corrected","full",["Approve","Mock evidence"],["Polygon"]),
  check("where addr has none","review-first","partial",["No reading","101.4","Approve"]),
  check("confirmed","review-confirmed","full",["Confirmed","Imagery","Approve"]),
  check("flagged","review-flagged","full",["Flagged","The figure can’t be right"]),
  check("yes or no","review-yes-no","full",["Yes","Document"]),
  check("with everything too long","review-long","long",["Mock evidence that goes on","A long mock note"]),
  check("an assistant doubts","review-doubted","full",[],["agentReviews"],["An assistant’s second look","mock-assistant disagrees","mock-second-assistant agrees"],[{press:"Agent review (2)",seen:"mock-assistant · rejected"}]),
  check("changed since an assistant looked","review-moved-on","full",[],[],["mock-assistant isn’t sure","This looked at an earlier version of the check."],[{press:"Agent review (1)",seen:"mock-assistant · uncertain"}]),
  check("with a picture as evidence","review-cited","full",["MOCK gutter and ridge"],["mock-photo-02"]),
  check("sent back","sent-back","full",["Sent back to Sam Madeup","Say which side of the driveway this was.","Take it back"],["review:sent-back"]),
  check("answered after it was sent back","sent-back-answered","full",[],[],["Recorded 97","Sent back to Kit Pretend"]),
  check("approved, the same as addr’s","approved-same","full",["Approved","Reopen review"]),
  check("approved, not used yet","approved-ready","full",["Preview & apply"]),
  check("approved, kept private","approved-private","full",["Private to this workspace."]),
  check("in use in addr","in-use","full",["Review & roll back","One register"],["approvedRevision"],["Applied to addr"]),
  check("in use, a roof’s height","in-use-roof","full",["Review & roll back"],["approvedRevision"],["Peak height"]),
  check("in use, a tree’s height","in-use-tree","full",["Review & roll back"],["approvedRevision"]),
  check("in use on both registers","in-use-both","full",["Both registers"],["peerUuid"],["Applied to both registers"]),
  check("in use until addr’s reading changed","in-use-changed","error",["addr’s reading has changed since this was saved"],["an earlier reading"]),
  check("rolled back and opened again","rolled-back","full",[],[],["Rolled back","Opened again"],[{press:"Revision history",seen:"Rolled back · approval"}]),
  check("turned down","rejected","full",["Rejected","slip of the pen"],[],["Turned down"]),
  check("with more history than fits","history-long","large",[],['"revision":206'],["Earlier changes are in the full record."],[{press:"Revision history (206)",seen:"Load revisions"}]),
  check("measured blind","blind-12","full",["Independent measurement"],["holdout"]),
  page("a reading that isn’t there","?properties=1&check=fact-00000000000000000000000000000000","error",[{path:api("items/fact-00000000000000000000000000000000"),status:404}],["Readings","Review queue"]),
  book("with a few checks",example,"","full",["approved","in review"]),
  book("with one field open",example,"&reading=observed.ground.surface","full",["Surface material","Couch grass"]),
  book("with no checks",house[1],"","empty",["Unchecked"]),
  book("with a whole visit planned",house[10],"&planned=1","full",["Planned","Record observation"],[has(api("items?projectId=property-data&tag=address:"+house[10].uuid),"Part of one mock visit.")],{phone:{seen:[at(house[10]),"Plan visit","Planned"]}}),
  book("showing what’s missing",example,"&gaps=all","partial",["No value yet"]),
  book("showing what’s missing about trees",example,"&gaps=trees","partial",["No value yet","Trunk diameter"]),
  book("beside the other register",example,"&compare=1","full",["Compare"]),
  book("with a correction in use",house[20],"&reading=roof.height","full",["0.4 m higher than addr’s reading"],[has("/api/v1/properties/"+house[20].uuid+"/record?dimension=roofs&limit=50",'"applied"')]),
  book("with a correction that no longer fits",house[22],"","error",["approved"],[has("/api/v1/properties/"+house[22].uuid+"/record?limit=5","could not be matched to current evidence")]),
  book("with an older check open",house[22],"&item="+link("in-use-changed"),"partial",["The source has changed"]),
  book("that is one of twelve units",homes.find(h=>h.kind==="units"),"","partial",[]),
  book("with a very long name",homes.find(h=>h.kind==="long"),"","long",[]),
  page("an address that isn’t there","?properties=1&addressUuid=00000000-0000-4000-8000-000000000000","error",[{path:"/api/v1/properties/00000000-0000-4000-8000-000000000000/record",status:404}],["Couldn’t open this record","Return to the queue"]),
  page("a photo opened as a reading","?properties=1&item=mock-photo-01","error",[],["Couldn’t open this record","This item is outside the property project."]),

  // Photos.
  page("photos","?view=photos","full",[list(street,"MOCK")],["MOCK street photos","Human review","Not reviewed"],inspector(["MOCK front of"],"Human review")),
  photo("new",street,"photo-new","empty",["Choose a drawing tool to add your first mark."],[],inspector(["0 annotations"],"Choose a drawing tool to add your first mark.")),
  photo("in review, with marks",street,"photo-review","full",["MOCK gutter and ridge","4 annotations","Agent review (2)"],["m-ridge"],{act:[{press:"Agent review (2)",seen:"Matches current evidence"}],...inspector(["MOCK gutter and ridge","4 annotations"],"Agent review (2)",{press:"Agent review (2)",seen:"Matches current evidence"})}),
  photo("approved",street,"photo-approved","full",["MOCK approved picture","Approved"],['"approved"']),
  photo("turned down",street,"photo-rejected","full",["MOCK turned down picture","Rejected"],["Taken from the wrong side"]),
  photo("with everything too long",street,"photo-long","long",["a tag that is rather longer","36 annotations"]),
  photo("cropped",street,"photo-crop","full",["Image crop","Reset crop"],['"crop"'],inspector([],"Reset crop")),
  photo("tall",street,"photo-tall","full",["MOCK tall picture"]),
  photo("whose file is lost",street,"photo-lost","error",["Source could not load (HTTP 404)."]),
  photo("that doesn’t match its address",street,"photo-mismatch","error",["The image address and the saved source do not match."]),
  photo("an assistant changed its mind about",street,"photo-doubt","full",["Agent review (2)"],["agentReviews"],{act:[{press:"Agent review (2)",seen:"Earlier evidence"}],...inspector([],"Agent review (2)",{press:"Agent review (2)",seen:"Earlier evidence"})}),
  photo("map with marks","mock-2-map","map-full","full",["MOCK street corner","3 annotations"],["Lid is cracked"]),
  photo("map with none","mock-2-map","map-empty","empty",["MOCK place with nothing marked","0 annotations"]),
  photo("map of the country","mock-2-map","map-far","partial",["MOCK the whole country"]),
  photo("scene with answers and evidence",scenes,"scene-full","full",["Roof lines","Edits stay separate from source feedback"],["analysisRefs"],{act:[{press:"History",seen:"Review history and provenance"},{press:"Analysis",seen:"Source evidence and analysis"},{press:"3D",seen:"512 × 512px"}]}),
  photo("scene nobody has answered",scenes,"scene-model","partial",["Edits stay separate from source feedback"]),
  photo("scene a person changed",scenes,"scene-edited","full",["In review"],["House and porch"]),
  photo("scene reviewed on another picture",scenes,"scene-stale","error",["This review is bound to a different model signature."]),
  photo("scene whose file is lost",scenes,"scene-lost","error",["Source could not load (HTTP 404)."]),
  photo("proposal, shadow",queue,"queue-shadow","full",["PROPOSED","Unanswered"],['"family":"shadow"'],items(["PROPOSED"],"Unanswered")),
  photo("proposal, two roofs in one",queue,"queue-cut","full",["PROPOSED"],['"family":"cut"']),
  photo("proposal, one roof in two",queue,"queue-join","full",["JOINED"],['"family":"join"']),
  photo("proposal, plants",queue,"queue-plants","full",["VEGETATION"],['"family":"veg"']),
  photo("proposal answered right",queue,"queue-right","full",["PROPOSED"],['"confirmed"']),
  photo("proposal answered partly",queue,"queue-partly","full",["PROPOSED"],['"needs_adjustment"']),
  photo("proposal answered wrong",queue,"queue-wrong","full",["PROPOSED"],['"rejected"']),
  photo("dataset report",report,"report-full","full",["Combined roof evidence","Needs closer review"],["sceneItems"],{act:[{press:"Roof map",seen:"190 / 190 roofs"},{press:".fw-segmented button:nth-of-type(3)",seen:"Processing snapshot"},{press:"Source inventory",seen:"mock/map.geojson"}]}),
  photo("report whose file is lost",report,"report-lost","error",["Source could not load (HTTP 404)."]),
  page("photos, project with nothing in it","?project=mock-6-empty","empty",[has(api("items?projectId=mock-6-empty"),'"items":[]')],["Add an image or map area","Add your first item"]),
  page("photos, several hundred","?project="+many,"large",[list(many,"of 420")],["Load more items","20+"],{act:[{press:"Load more items",seen:"40+"}],...items([],"Load more items",{press:"Load more items",seen:"40+"})}),
  page("photos, found by title","?project="+many+"&q=picture+7+of","partial",[has(api("items?projectId="+many+"&query=picture+7+of"),"MOCK picture 7 of 420")],["MOCK picture 7 of 420","All search results loaded"],items([],"All search results loaded")),
  page("photos, found by tag","?project="+many+"&tag=rare","partial",[has(api("items?projectId="+many+"&tag=rare"),"MOCK picture 51 of 420")],["Only tag","rare","MOCK picture 51 of 420"],items([],"Only tag")),
  page("photos, nothing found","?project="+many+"&q=zzz","empty",[has(api("items?projectId="+many+"&query=zzz"),'"items":[]')],["No matching items."],items([],"No matching items.")),
  page("photos, project with a long name","?project="+"mock-8-long","long",[has(api("projects?limit=500"),"mock-8-long")],["MOCK project with a name that is far too long"],items([],"MOCK project with a name that is far too long")),
  page("photos, project that isn’t there","?project=nowhere","error",[has(api("projects?limit=500"),street)],["Link opened differently","is not available on this server"]),
  page("photos, item that isn’t there","?project="+street+"&item=nowhere","error",[{path:api("items/nowhere"),status:404}],["Link opened differently","was not found in this project."]),
  page("photos, item of another project","?project="+street+"&item=mock-map-01","error",[list(street,"MOCK")],["Link opened differently","belongs to another project"]),

  page("Corrections","?view=corrections","full",[has(api("items?projectId=property-data&status=approved&limit=250"),"approvedRevision")],["Approved, not used yet","In use","Approved, and kept private","What it changes"]),
  page("People","?view=people","empty",[has(api("info"),'"storage":"sqlite"')],["Only you","This Fieldwork service has no teams."]),
  page("Exports","?view=exports","full",[has(api("projects?limit=500"),"Property data","Suburb data")],["Download a project","Property data","Suburb data","MOCK dataset report"],{act:[{press:'button[aria-label="Download MOCK scenes"]',seen:"MOCK scenes downloaded."}]}),
  page("Where addr stands","?view=addr","full",[has("/api/queues/summary","roof_review")],["Waiting on a person","The suburb scan","What’s missing","What the model learns from"],{act:[{press:"Count them now",seen:"Photos checked right through"}]}),
  page("Reported posts, off","?view=reports","empty",[],["Reported posts are off","task community:reports"]),

  // Data gaps.
  page("gaps, homes and blocks","?properties=1&quality=1","full",[gap("suburb=MOOROOLBARK&metric=width",'"addresses"')],["Data quality"]),
  page("gaps, one home picked","?properties=1&quality=1&metric=crowns&focus="+example.uuid,"full",[gap("suburb=MOOROOLBARK&metric=crowns",'"addresses"')],[]),
  ...["missing","conflict","outlier","linked","review"].map(signal=>page("gaps, "+signal,"?properties=1&quality=1&metric=width&signal="+signal,"partial",[gap("suburb=MOOROOLBARK&metric=width&signal="+signal,'"page"')],["Data quality"])),
  page("gaps, a street searched for","?properties=1&quality=1&metric=width&q=lorem","partial",[],["Data quality"]),
  page("gaps, a suburb addr doesn’t have","?properties=1&quality=1&suburb=NOWHERE","error",[],["Couldn’t load this comparison"]),
  page("gaps, suburbs","?properties=1&suburbs=1","full",[has("/api/suburbs/quality?measure=planning&queue=coverage",'"issues"')],["Suburb evidence","missing nationally","Workspace checks ("]),
  page("gaps, a suburb figure in review","?properties=1&suburbs=1&item="+link("suburb-review"),"full",[has(api("items/"+link("suburb-review")),place.name)],["Save for review"]),
  page("gaps, a suburb figure approved","?properties=1&suburbs=1&item="+link("suburb-confirmed"),"full",[has(api("items/"+link("suburb-confirmed")),'"approved"')],["Reopen review"]),
  page("gaps, a suburb figure turned down","?properties=1&suburbs=1&item="+link("suburb-rejected"),"full",[has(api("items/"+link("suburb-rejected")),'"rejected"')],["Reopen review"]),
  page("gaps, a suburb figure from an earlier release","?properties=1&suburbs=1&item="+link("suburb-changed"),"error",[has(api("items/"+link("suburb-changed")),"an earlier release")],["This reading belongs to a different source."]),
  page("gaps, model accuracy","?properties=1&benchmark=1","full",[has(api("items?projectId=property-data&tag=holdout&limit=250"),'"independent":true')],["Model accuracy","10 approved","Held-out measurements"]),
  page("gaps, a home to measure blind","?properties=1&benchmark=1&measure="+house[28].uuid,"full",[has("/api/v1/properties/"+house[28].uuid+"/record?limit=5",house[28].address),has(api("items/"+link("plan-blind")),"metric.")],[at(house[28]),"Estimates and previous notes stay hidden."]),
  page("gaps, a home that isn’t there to measure","?properties=1&benchmark=1&measure=00000000-0000-4000-8000-000000000000","error",[],["Couldn’t open measurement"]),
];
