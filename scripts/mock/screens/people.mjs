// Community, homes for sale, the 3D map, address search and the pages that belong to nothing else.
// The records come from scripts/mock/data/10-addresses, 30-community, 31-homes-for-sale and 32-map.
import { homes,place,streets } from "../world.mjs";

const by=kind=>homes.find(h=>h.kind===kind),plain=homes.filter(h=>h.kind==="house" && h.id!==29790),example=homes.find(h=>h.id===29790);
const map=(home,more="")=>"/map?address="+home.id+"&addressUuid="+home.uuid+more,at=(lat,lon)=>"/map?lat="+lat+"&lon="+lon;
const address=(home,...has)=>[{path:"/api/address?address="+home.id+"&addressUuid="+home.uuid,status:200,has:[home.address,...has]}];
const community=(name,query,state,seen,has,more={})=>({name:"Community: "+name,path:"/community"+(query && "?"+query),state,needs:"data/community",text:["Community","Opening discussions"],
  reads:[{path:"/api/community?"+query,status:more.status ?? 200,has}],seen,...(more.act && {act:more.act})});
const street=name=>encodeURIComponent(place.sal+":"+name),in_="place="+place.sal;
const forSale=(name,id,state,seen,has,more={})=>({name:"Home for sale: "+name,path:"/homes/"+id,state,needs:"data/listings",text:["Homes","Opening the home"],reads:[{path:"/api/homes/"+id,status:more.status ?? 200,has}],seen});

const screens=[
  // Community
  community("the whole country","","full",["Australia","Community","National only","A question for the whole country"],["A question for the whole country","\"more\":true"]),
  community("one state","place=VIC","full",["Victoria","VIC only"],["A question for the whole state"]),
  community("a suburb with many threads",in_,"large",["Mooroolbark through the day","Page 1","Words that don’t wrap","This suburb only"],["Words that don’t wrap","\"more\":true","\"hour\":8"],{act:[{press:"Next",seen:"Page 2"},{press:"[aria-label='Search and filter posts']",seen:"All topics"}]}),
  community("the last page",in_+"&offset=75","partial",["Page 6","Previous"],["\"more\":false"]),
  community("most votes first",in_+"&sort=Top","full",["What would make Mockingbird Parade easier to cross?","128"],["\"score\":128"]),
  community("one topic, this suburb only",in_+"&only=1&topic=Planning","partial",["What do three sources say about the made-up hall?"],["made-up hall"]),
  community("posts about eight in the morning",in_+"&hour=8","partial",["Parked cars at eight","2 notes for this hour","Posts about any hour"],["Parked cars at eight","\"notes\":2"]),
  community("a search that finds nothing",in_+"&q=zebra","empty",["No matching posts","Clear filters"],["\"results\":[]"],{act:[{press:"Clear filters",seen:"Page 1"}]}),
  community("a street","place="+street(streets[1]),"full",["Sample Street","Speed on Sample Street","This street only"],["Speed on Sample Street"]),
  community("a street with a very long name","place="+street(streets[7]),"long",["The Very Long And Completely Invented Street Name Esplanade"],["A thread on a street with a very long name"]),
  community("a street with nothing said","place="+street("LOREM LANE"),"empty",["Lorem Lane","Nobody has said yet"],["\"results\":[]","\"hours\":[]"]),
  community("a home","place="+example.uuid,"full",["27 Mockingbird Parade","Is the side gate on the easement?","keep residents’ details private"],["Is the side gate on the easement?"]),
  community("a unit","place="+by("units").uuid,"full",["Unit 1 7 Sample Street","Can a unit in a row have solar panels?"],["Can a unit in a row"]),
  community("a home with nothing said","place="+plain[12].uuid,"empty",["4 Mockingbird Parade"],["\"results\":[]"]),
  community("a territory with nothing said","place=NT","empty",["Northern Territory"],["\"results\":[]"]),
  community("a place that doesn’t exist","place=nowhere","error",["All communities","We couldn’t find that location in the current register."],["We couldn’t find that location"],{status:404}),
  community("following, signed out","view=following","empty",["Sign in to view places you follow"],["Sign in to take part"],{status:401,act:[{press:"Sign in",seen:"Create a profile"}]}),
  community("my threads, signed out","view=mine","empty",["Sign in to view your threads"],["Sign in to take part"],{status:401}),
  community("replies, signed out","view=replies","empty",["Sign in to view your replies"],["Sign in to take part"],{status:401}),
  community("a long post","thread=101","long",["Everything I’ve noticed on one corner","That’s it.","0 replies"],["That’s it."]),
  community("a one-word post","thread=102","partial",["Bins?","Thursday"],["Thursday"]),
  community("a thread with no replies","thread=103","empty",["Does the mock library open on Sundays?","0 replies","Write a reply"],["\"comments\":[]"]),
  community("a thread with 258 replies, one ten deep","thread=104","large",["258 replies","Ten replies deep.","Deleted by the author","Removed by a moderator","Edited","Load more replies"],["\"replies\":258","\"more\":true"],
    {act:[{press:"Load more replies",seen:"258 replies"},{press:"[aria-label='Collapse replies']",seen:"Show replies"}]}),
  community("a thread a moderator hid","thread=105","error",["This post is no longer available."],["This post is no longer available."],{status:404}),
  community("a thread its author deleted","thread=106","partial",["Deleted by the author","I’d keep the garden and change the fence.","2 replies"],["\"removed\":\"Deleted by the author\""]),
  community("a reported thread with a score below nothing","thread=107","full",["Buy cheap mock watches here","-9"],["\"score\":-9"]),
  community("a thread with three sources","thread=108","full",["Sources when posted","What do three sources say about the made-up hall?","The source has changed.","Withdrawn since this was posted"],["\"sources\":[{"]),
  community("a thread with a title and one source","thread=109","partial",["Source when posted","Should the sample reserve get lights?"],["\"body\":\"\"","\"sources\":[{"]),
  community("a question written in several voices","thread=110","full",["Maya","Tess","Leon","Persona by @Robin_Sample"],["\"persona\":\"maya\""]),
  community("a post about one hour","thread=113","full",["Around 5 pm","@Bartholomew_Placeholder1"],["\"hour\":17"]),
  community("words that don’t wrap, and tags as text","thread=115","long",["Words that don’t wrap","<b>Tags stay as text</b>"],["Averylongword"]),
  community("an edited post","thread=116","full",["Edited","The mock bakery has moved"],["\"edited\":1"]),
  community("a post that isn’t there","thread=999999","error",["This post is no longer available."],["This post is no longer available."],{status:404}),
  {name:"Reported posts, before they’re turned on",path:"/annotations?view=reports",state:"empty",needs:"data/community",seen:["Reported posts are off","task community:reports"]},

  // Homes for sale
  {name:"Homes for sale",path:"/homes",state:"large",needs:"data/listings",text:["Homes","Opening homes for sale"],reads:[{path:"/api/homes",status:200,has:["mock-example","mock-home-32","Mock listings, made up"]},{path:"/api/homes?count=1",status:200,has:["48"]}],
    seen:["Homes with sun at 3 pm","48 homes","Narrow it down","No photo supplied","Contact agent","Listings from","Mock listings, made up"],
    act:[{press:"Price",seen:"48 homes"},{press:"Land over 1,000 m²",seen:"No homes match all of that"}],
    phone:{act:[{press:"Price",seen:"48 homes"},{press:"Narrow it down",seen:"Land over 1,000 m²"},{press:"Land over 1,000 m²",seen:"No homes match all of that"}]}},
  forSale("everything known","mock-example","full",["27 Mockingbird Parade","$890,000 to $970,000","Ask Mock Realty","The day at this home","What the ad says, checked","addr’s reading agrees","addr’s reading differs","Partly","addr can’t tell","When you can look","In the seller’s words","For sale nearby"],["sun-filled backyard","\"winter\":["]),
  forSale("no price","mock-no-price","partial",["Contact agent","Sold by Sample Homes","No open time given"],["Contact agent"]),
  forSale("no photo","mock-no-photo","partial",["Offers over $612,000"],["\"photos\":[]"]),
  forSale("one photo and no words","mock-one-photo","partial",["$745,000","8:30 am"],["mock-front-11"]),
  forSale("two photos","mock-two-photos","full",["$1,050,000 to $1,150,000"],["mock-bedroom-13"]),
  forSale("thirty photos","mock-many-photos","large",["Thirty photos, the most a home can have.","When you can look"],["mock-plan-30"]),
  forSale("photos and no words","mock-photos-no-words","partial",["More photos"],["\"text\":\"\""]),
  forSale("under offer","mock-under-offer","full",["Under offer"],["under-offer"]),
  forSale("vacant land with a size that differs","mock-land","partial",["Vacant land","702 m² of land"],["702"]),
  forSale("a unit","mock-unit","partial",["1/7 Sample Street"],["Shares its pin"]),
  forSale("no lot mapped","mock-no-lot","partial",["3 Placeholder Avenue"],["no mapped lot"]),
  forSale("a roof nobody can read","mock-unsure-roof","partial",["14 Placeholder Avenue"],["shady garden"]),
  forSale("long address, long ad","mock-long-address","long",["1 The Very Long And Completely Invented Street Name Esplanade","Expressions of interest","There is no complete terrain grid"],["This is mock wording"]),
  forSale("an address addr doesn’t have","mock-not-in-addr","empty",["1 Nowhere Near Here Road","This home isn’t linked to an address that addr has measured."],["isn’t linked"]),
  forSale("an ad that names another home’s record","mock-wrong-record","empty",["999 Sample Street","This home isn’t linked to an address that addr has measured."],["isn’t linked"]),
  forSale("ended yesterday","mock-expired","error",["This home isn’t on addr.","All homes for sale"],["This home isn’t on addr."],{status:404}),
  {name:"Home for sale: an address with capitals in it",path:"/homes/Not-A-Home",status:404,state:"error",needs:"data/listings",text:["Page not found"],seen:["Nothing at this address"]},

  // The 3D map
  {name:"Map: the example home, with a CRM record",path:map(example),state:"full",needs:"data/australia_geo.db, data/australia_tiles.mbtiles, public/address-roofs.json",text:["Map layers","Address CRM"],
    reads:[...address(example),{path:"/api/nearby?lat="+example.point[1]+"&lon="+example.point[0]+"&radius=500&limit=60",status:200,has:["Mock"]},{path:"/address-roofs.json",status:200,has:["27 MOCKINGBIRD PARADE","rooflines"]},{path:"/api/homes?count=1",status:200,has:["48"]}],
    seen:["27 Mockingbird Parade","Photos","Tools","Nearby places"],act:[{press:"Address CRM",seen:"Address metadata"}],
    phone:{seen:["27 Mockingbird Parade","Layers and details"],act:[{press:".address-handle",seen:"Nearby places"},{press:"Address CRM",seen:"Address metadata"}]}},
  {name:"Map: the CRM record, full",path:map(example,"&crm=1"),state:"full",needs:"data/australia_geo.db",text:["Address CRM"],reads:address(example),seen:["Address metadata","two crowns, one with a gap","roof-box proposal","Mock letterbox","Pipeline observation for review."]},
  {name:"Map: a CRM record too long for its boxes",path:map(plain[8],"&crm=1"),state:"long",needs:"data/australia_geo.db",reads:address(plain[8]),seen:["Address metadata","a label that goes on for a good deal longer","Mock place 14"]},
  {name:"Map: a corrected roof",path:map(plain[2],"&crm=1"),state:"full",needs:"data/australia_geo.db",reads:[...address(plain[2]),{path:"/address-roofs.json",status:200,has:["\"boundary_source\":\"crm\"","terracotta"]}],seen:["moved to the eaves"]},
  {name:"Map: a CRM shape the editor can’t open",path:map(plain[12],"&crm=1"),state:"error",needs:"data/australia_geo.db",reads:address(plain[12]),seen:["a line, not an outline"]},
  {name:"Map: a CRM record set aside by the roof tools",path:map(plain[16],"&crm=1"),state:"partial",needs:"data/australia_geo.db",reads:address(plain[16]),seen:["Address metadata","No overrides."]},
  {name:"Map: no CRM record",path:map(plain[5],"&crm=1"),state:"empty",needs:"data/australia_geo.db",reads:address(plain[5]),seen:["no CRM edits yet","No overrides."]},
  {name:"Map: 3D Studio",path:map(example,"&studio=1"),state:"full",needs:"public/address-roofs.json",reads:address(example),seen:["27 MOCKINGBIRD PARADE"]},
  {name:"Map: 3D Studio for a vacant lot",path:map(by("empty"),"&studio=1"),state:"empty",needs:"public/address-roofs.json",reads:address(by("empty")),seen:["10 SAMPLE STREET","This address has no extracted 3D roof record."]},
  {name:"Map: 3D Studio, roof set aside in the CRM",path:map(plain[16],"&studio=1"),state:"empty",needs:"public/address-roofs.json",reads:address(plain[16]),seen:["12 MOCKINGBIRD PARADE","Aerial outline"]},
  {name:"Map: twelve units on one pin",path:map(by("units")),state:"large",needs:"data/australia_geo.db",reads:[{path:"/api/address?address="+by("units").id+"&units=all",status:200,has:["\"count\":12","UNIT 12 7 SAMPLE STREET"]}],seen:["Choose from 12 addresses at this point"],act:[{press:"Choose from 12 addresses at this point",seen:"Choose an address"}],
    phone:{seen:["UNIT 1 7 SAMPLE STREET"],act:[{press:".address-handle",seen:"Choose from 12 addresses at this point"},{press:"Choose from 12 addresses at this point",seen:"Choose an address"}]}},
  {name:"Map: a point shared by twelve units",path:at(by("units").point[1],by("units").point[0]),state:"large",needs:"data/australia_geo.db",reads:[{path:"/api/reverse?lat="+by("units").point[1]+"&lon="+by("units").point[0]+"&radius=300",status:200,has:["7 SAMPLE STREET"]}],seen:["Choose an address"]},
  {name:"Map: a very long address",path:map(by("long")),state:"long",needs:"data/australia_geo.db",reads:address(by("long")),seen:["1 THE VERY LONG AND COMPLETELY INVENTED STREET NAME ESPLANADE"]},
  {name:"Map: an address in no other register",path:"/map?address=990001",state:"partial",needs:"data/australia_geo.db",reads:[{path:"/api/address?address=990001",status:200,has:["Sampleton"]}],seen:["27 MOCKINGBIRD PARADE"]},
  {name:"Map: an address with no number",path:"/map?address=990004",state:"partial",needs:"data/australia_geo.db",reads:[{path:"/api/address?address=990004",status:200,has:["NO NUMBER ROAD, Sampleton"]}],seen:["NO NUMBER ROAD"]},
  {name:"Map: searching for an address",path:"/map",state:"full",needs:"data/australia_geo.db",text:["Map layers"],reads:[
    {path:"/api/search?q=27%20mockingbird",status:200,has:["27 MOCKINGBIRD PARADE, Mooroolbark","27 MOCKINGBIRD PARADE, Sampleton"]},{path:"/api/search?q=sample%20street",status:200,has:["1 SAMPLE STREET"]},{path:"/api/search?q=5%20twice%20street",status:200,has:["\"ambiguous\":true"]},
    {path:"/api/search?q=3/7%20sample%20st",status:200,has:["UNIT 3 7 SAMPLE STREET"]},{path:"/api/search?q=27%20mokingbird%20parade",status:200,has:["\"suggestion\":true"]},{path:"/api/search?q=zzzz",status:200,has:["\"results\":[]"]},{path:"/api/search?q=x&limit=0",status:400,has:["\"results\":[]"]},
    {path:"/api/search?q=lorem%20station",status:200,has:["Lorem Station"]},{path:"/api/stats",status:200,has:["Mock district"]},{path:"/api/reverse?lat=x&lon=1",status:400,has:["Invalid coordinates"]}],seen:["Places","Address points"],phone:{seen:["Address, suburb or council"],act:[{press:".address-handle",seen:"Address points"}]}},
  {name:"Map: a point with no address near it",path:at(-37.8,145.33),state:"empty",needs:"data/australia_geo.db",reads:[{path:"/api/reverse?lat=-37.8&lon=145.33&radius=300",status:200,has:["\"address\":null"]}],seen:["No registered address point within 300 m of the pin."],phone:{seen:["Selected point"],act:[{press:".address-handle",seen:"No registered address point within 300 m of the pin."}]}},
  {name:"Map: an address that isn’t in the register",path:"/map?address=5",state:"error",needs:"data/australia_geo.db",reads:[{path:"/api/address?address=5",status:404,has:["absent from the local register"]}],seen:["This location could not be loaded."]},
  {name:"Map: a link that names another address",path:map(example,"&addressName=1%20Somewhere%20Else"),state:"error",needs:"data/australia_geo.db",reads:address(example),seen:["This search result differs from the local register."]},
  {name:"Map: a link with a broken address",path:"/map?address=abc",state:"error",needs:"",seen:["This link contains an invalid address identifier."]},
  {name:"Map: a link with a broken point",path:"/map?lat=900&lon=1",state:"error",needs:"",seen:["This link contains invalid map coordinates."]},

  // Everything else
  {name:"Everything addr does",path:"/everything",state:"full",needs:"",text:["Everything addr does","things to try","Search any address, street or suburb","Try it here","Move the sun and see who gets it","Start with a question"],reads:[{path:"/api/homes?count=1",status:200,has:["48"]}],seen:["Find a feature","Homes in order of their sun, hour by hour"]},
  {name:"Page not found",path:"/nothing-here",status:404,state:"error",needs:"",text:["Nothing at this address","Browse suburbs"],seen:["Nothing at this address"]},
];
export default screens;

/**
 * The pages only a member sees. Their address is the same for everyone, so a check has to sign in first: send the cookie
 * addr_community=<session(sha,as)> from scripts/mock/data/30-community.mjs, or sign in on the page with the name in `as`
 * and the password "mock password".
 */
const member=(as,name,query,state,seen,has)=>({as,name:"Community: "+name,path:"/community"+(query && "?"+query),state,needs:"data/community",reads:[{path:"/api/community?"+query,status:200,has}],seen});
export const signedIn=[
  member("Pat_Example","places followed, one of them gone","view=following","full",["Following","Sample Street, Mooroolbark VIC","9 Gone Lane, Mooroolbark VIC"],["9 Gone Lane"]),
  member("Pat_Example","my threads","view=mine","large",["My threads","Page 1"],["\"own\":true"]),
  member("Pat_Example","more than 99 unread replies","view=replies","large",["Replies to me","99+","Mark all read","replied to you"],["\"response\":{"]),
  member("Pat_Example","my own thread, with edit and delete","thread=104","full",["258 replies","@Pat_Example"],["\"own\":true"]),
  member("Pat_Example","a thread I’ve reported","thread=107","full",["Buy cheap mock watches here"],["\"reported\":true"]),
  member("Robin_Sample","a member whose writing model has stopped",in_,"error",["@Robin_Sample"],["\"localWriter\":true"]),
  member("New_Neighbour","nothing followed yet","view=following","empty",["No posts from followed places yet"],["\"following\":[]"]),
  member("New_Neighbour","no threads yet","view=mine","empty",["No threads yet"],["\"results\":[]"]),
  member("New_Neighbour","no replies yet","view=replies","empty",["No replies yet"],["\"results\":[]"]),
];
