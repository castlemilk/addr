// Fieldwork's Photos page: drawn pictures, places on the map, scenes with their outlines, a queue of an assistant's
// proposals, a dataset report, an empty project and a very large one. Every picture has MOCK written across it.
import { createRequire } from "node:module";
import path from "node:path";

const px=512,scale=.1,far=px*scale/2; // A scene is 512 pixels across, 10 cm to the pixel, with its home in the middle.
const words=(text,times)=>Array(times).fill(text).join(" ");

export async function photos({world,root,work}) {
  const sharp=createRequire(path.join(root,"package.json"))("sharp"),{homes,sha,at}=world,roll=world.dice("fieldwork photos");
  const paint=(width,height,back,body)=>sharp(Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="${back}"/>${body}
    <text x="50%" y="${height*.94}" font-family="sans-serif" font-size="${Math.round(width/14)}" font-weight="700" text-anchor="middle" fill="#fff" fill-opacity=".8">MOCK</text></svg>`)).png().toBuffer();
  const picture=async (...args)=>work.asset(await paint(...args),"image/png");
  const image=(asset,width,height,more={})=>({...asset,width,height,attribution:"Mock picture, drawn by scripts/mock",...more});
  const {project,save,steps,review,name}=work;
  const point=(id,x,y,labelId="",notes)=>({id,labelId,geometry:{type:"Point",coordinates:[x,y]},...(notes && {notes})});
  const line=(id,points,labelId="",notes)=>({id,labelId,geometry:{type:"LineString",coordinates:points},...(notes && {notes})});
  const area=(id,points,labelId="",notes,properties)=>({id,labelId,geometry:{type:"Polygon",coordinates:[[...points,points[0]]]},...(notes && {notes}),...(properties && {properties})});
  const rect=(x,y,w,h)=>[[x,y],[x+w,y],[x+w,y+h],[x,y+h]];

  // Street photos: one of each answer, each kind of mark, a crop, and pictures that don't load.
  const street="mock-1-street";
  await project(street,"MOCK street photos","Drawn pictures, not photographs. One for each answer a person can give.",{gutter:["Gutter","#0891b2"],ridge:["Ridge","#e11d48"],tree:["Tree","#059669"],unused:["A label with a very long name that nothing uses yet, to see where it wraps","#7c3aed"]});
  const front=home=>paint(960,640,"#a9c4d6",`<rect y="430" width="960" height="210" fill="#7c8f66"/><rect x="250" y="260" width="460" height="230" fill="#e8dcc6"/><path d="M220 270 480 130 740 270Z" fill="#8a4b3c"/><rect x="320" y="330" width="90" height="80" fill="#5b7486"/><rect x="560" y="330" width="80" height="160" fill="#54433a"/><circle cx="830" cy="330" r="90" fill="#4f6b45"/>
    <text x="24" y="44" font-family="sans-serif" font-size="26" fill="#26323a">${home.address.split(",")[0]}</text>`);
  const house=homes.filter(h=>h.kind==="house"),shot=async home=>image(await work.asset(await front(home),"image/png"),960,640);
  const marks=[line("m-ridge",[[.23,.42],[.5,.2],[.77,.42]],street+"-ridge","The ridge line, as drawn."),area("m-front",rect(.26,.4,.48,.36),street+"-gutter","The front wall.",{shape:"rectangle"}),point("m-door",.625,.62),area("m-tree",[[.78,.4],[.86,.36],[.96,.46],[.93,.64],[.8,.64]],street+"-tree")];
  const item=(id,title,source,more={})=>({id,projectId:street,adapter:"image",title,source,status:"unreviewed",tags:["mock"],notes:"",metadata:{origin:"mock"},annotations:[],...more});
  name("photo-new",await save(item("mock-photo-01","MOCK front of 1 Mockingbird Parade",await shot(house[0])),3));
  const cited=name("photo-review",await steps(item("mock-photo-02","MOCK gutter and ridge",await shot(house[1]),{annotations:marks,status:"in_review",tags:["mock","roof","north side"]}),[[6,{}],[4,{notes:"Is the ridge straight?"}],
    [3,review("needs_adjustment","The tree outline takes in some of the sky.",{annotationId:"m-tree"})],[2,review("approved","The ridge and the front wall match the picture.")]]));
  name("photo-approved",await steps(item("mock-photo-03","MOCK approved picture",await shot(house[2]),{annotations:marks.slice(0,2)}),[[20,{status:"in_review"}],[18,{status:"approved",notes:"Looks right."}]]));
  name("photo-rejected",await steps(item("mock-photo-04","MOCK turned down picture",await shot(house[3])),[[20,{status:"in_review"}],[17,{status:"rejected",notes:"Taken from the wrong side of the street."}]]));
  name("photo-long",await steps(item("mock-photo-05","MOCK picture with a title that goes on for a good deal longer than any of the rows, headings or buttons it will ever have to be shown in",await shot(house[4]),
    {annotations:Array.from({length:36},(_,n)=>point("p-"+n,.08+(n%9)*.1,.2+Math.floor(n/9)*.18,n%3 ? street+"-tree" : "",n===4 ? words("A long note on one small mark.",60) : undefined)),status:"in_review",tags:Array.from({length:14},(_,n)=>n===3 ? "a tag that is rather longer than the others are" : "tag "+(n+1))}),
    [[9,{notes:words("A long mock note about this picture.",220)}]]));
  name("photo-crop",await save(item("mock-photo-06","MOCK cropped to the front door",await shot(house[5]),{crop:{x:.52,y:.42,width:.24,height:.4},annotations:[point("m-door",.625,.62,street+"-gutter")]}),5));
  name("photo-tall",await save(item("mock-photo-07","MOCK tall picture",image(await picture(360,1400,"#c9b8a6",`<rect x="120" width="120" height="1400" fill="#8d8f96"/>`),360,1400),{annotations:[line("m-pipe",[[.5,.02],[.5,.9]],street+"-gutter")]}),5));
  name("photo-lost",await save(item("mock-photo-08","MOCK picture whose file is lost",{...image({url:"/api/v1/assets/"+sha("no such picture"),sha256:sha("no such picture"),contentType:"image/png"},960,640)}),7));
  name("photo-mismatch",await save(item("mock-photo-09","MOCK picture that doesn’t match its address",{...image({url:"/api/v1/assets/"+sha("one picture"),sha256:sha("another picture"),contentType:"image/png"},960,640)}),7));
  // An assistant's opinion of an earlier version, and one that it changed its mind about.
  name("photo-doubt",await steps(item("mock-photo-10","MOCK picture an assistant disagrees about",await shot(house[6]),{annotations:marks,status:"in_review"}),[[8,{}],[7,review("uncertain","The tree hides half of the roof.")],[6,review("rejected","The ridge is drawn along a shadow, not the roof.")],
    [5,review("approved","This is a tree.",{reviewer:"mock-second-assistant",annotationId:"m-tree",vegetationType:"tree"})],[4,item=>save({...item,annotations:item.annotations.map(m=>m.id==="m-tree" ? {...m,geometry:area("x",[[.76,.36],[.86,.3],[.98,.46],[.93,.7],[.8,.68]]).geometry} : m)},4)]]));

  // Places on the map.
  const map="mock-2-map";
  await project(map,"MOCK places on the map","Made-up places around the mock streets.",{kerb:["Kerb","#d97706"],pit:["Drain pit","#2563eb"]});
  const spot=(id,title,center,zoom,more={})=>({id,projectId:map,adapter:"map",title,source:{center,zoom,attribution:"Mock source, made up"},status:"unreviewed",tags:["mock"],notes:"",metadata:{origin:"mock"},annotations:[],...more});
  name("map-full",await save(spot("mock-map-01","MOCK street corner",at(0,-190),18,{status:"in_review",annotations:[line("kerb",[at(-60,-185),at(60,-185)],map+"-kerb"),point("pit",...at(12,-184),map+"-pit","Lid is cracked, in this mock."),area("verge",[at(-40,-183),at(40,-183),at(40,-180),at(-40,-180)])]}),4));
  name("map-empty",await save(spot("mock-map-02","MOCK place with nothing marked",at(80,60),17),4));
  name("map-far",await save(spot("mock-map-03","MOCK the whole country",[134,-26],4),30));

  // Scenes: a drawn aerial, a model's outlines, a person's review with its history, and the evidence behind them.
  const frame={image_width:px,image_height:px,pixel_to_meters:[[scale,0],[0,-scale],[-far,far]],meters_to_pixel:[[1/scale,0],[0,-1/scale],[px/2,px/2]]};
  const dot=([x,y])=>[+(px/2+x/scale).toFixed(2),+(px/2-y/scale).toFixed(2)];
  async function scene(home,id,{proposals=[]}={}) {
    const [cx,cy]=world.metres(home.point),{house:h}=home,local=(x,y,w,l)=>[[x-cx,y-cy],[x-cx+w,y-cy],[x-cx+w,y-cy+l],[x-cx,y-cy+l]],around=homes.filter(o=>o.house && Math.abs(world.metres(o.point)[0]-cx)<far && Math.abs(world.metres(o.point)[1]-cy)<far && o.id!==home.id && !o.unit);
    const model=(w,l,height,more={})=>({height_m:height,base_m:0,height_source:"mock",height_verified:false,width_m:+w.toFixed(2),length_m:+l.toFixed(2),area_m2:+(w*l).toFixed(1),rotation_deg:0,color:"#b86b54",...more});
    const thing=(name,kind,label,ring,shape,more={})=>({id:name,kind,label,ring:ring.map(dot),status:"candidate",geometry_reviewed:false,source:"mock:model",score:.8,model:shape,...more});
    const main=local(h.x,h.y,h.w,h.h),mid=(main[0][0]+main[1][0])/2,eave=h.height-1.2;
    const faces=[[[main[0],[mid,main[0][1]],[mid,main[3][1]],main[3]],[eave,h.height,h.height,eave]],[[[mid,main[0][1]],main[1],main[2],[mid,main[3][1]]],[h.height,eave,eave,h.height]]];
    const objects=[thing("house","building","House",main,model(h.w,h.h,h.height),{score:.94,address_id:home.id,group_id:"home",roof_type:"gable",roof_parts:faces.map(([ring_meters,ring_z])=>({ring_meters,ring_z})),roof_lines:[{line_meters:[[mid,main[0][1]],[mid,main[3][1]]],kind:"ridge"}]}),
      thing("car","car","Car",local(cx+4,cy-15,1.9,4.4),model(1.9,4.4,1.5,{color:"#3d5a80"}),{score:.55}),
      ...around.slice(0,6).map((o,n)=>thing("next-"+n,"building","House next door",local(o.house.x,o.house.y,o.house.w,o.house.h).map(p=>p.map(v=>Math.max(-far,Math.min(far,v)))),model(o.house.w,o.house.h,o.house.height),{visibility:"truncated"})),
      ...home.trees.map((t,n)=>thing("tree-"+n,"tree","Tree",Array.from({length:10},(_,i)=>[t.x-cx+t.radius*Math.cos(i*Math.PI/5),t.y-cy+t.radius*Math.sin(i*Math.PI/5)]),model(t.radius*2,t.radius*2,t.height,{color:"#4f6b45"}))),
      ...(home.shed ? [thing("shed","building","Shed",local(home.shed.x,home.shed.y,home.shed.w,home.shed.h),model(home.shed.w,home.shed.h,2.4),{group_id:"home",structure_kind:"shed",score:.42})] : []),...proposals.map(make=>make({thing,model,local,cx,cy,h}))]
      .filter(o=>new Set(o.ring.map(String)).size===o.ring.length);
    const colour={building:"#9c5b48",tree:"#4f6b45",car:"#3d5a80",vegetation:"#7da05c",driveway:"#aaa79f"};
    const png=await paint(px,px,"#8a9a70",`<rect y="430" width="512" height="60" fill="#77777a"/>`+objects.filter(o=>!/^agent-proposal/.test(o.source)).map(o=>`<polygon points="${o.ring.map(p=>p.join(",")).join(" ")}" fill="${colour[o.kind] ?? "#999"}"/>`).join(""));
    const picture=await work.asset(png,"image/png"),snapshot={schema_version:1,id,address_id:home.id,cohort:null,title:home.address,centroid:{lon:home.point[0],lat:home.point[1]},image_sha256:picture.sha256,...frame,objects,groups:[{id:"home",label:"One home"}],scans:{building:{status:"complete",count:objects.length,prompt:"mock"}},height_note:"Mock heights, made up."};
    snapshot.model_signature=sha(JSON.stringify(snapshot));
    return {home,id,objects,picture,snapshot,model:await work.asset(snapshot)};
  }
  const answer={house:["confirmed",true],"tree-0":["confirmed",true],car:["rejected",false],shed:["needs_adjustment",false]};
  async function reviewed(made,signature=made.snapshot.model_signature) {
    const now=made.objects.map(o=>answer[o.id] ? {...o,status:answer[o.id][0],geometry_reviewed:answer[o.id][1],...(o.id==="shed" && {review_issues:["outline","height"],notes:"The outline misses the lean-to."})} : o);
    const base={model_signature:signature,groups:made.snapshot.groups,reviewed_classes:["building"]};
    return work.asset({...base,revision:3,objects:now,updated_at:world.daysAgo(12),updated_by:"local-admin",history:[{...base,revision:2,objects:now.map((o,n)=>n ? made.objects[n] : o),updated_at:world.daysAgo(14),updated_by:"local-admin"},{...base,revision:1,objects:made.objects,updated_at:world.daysAgo(15),updated_by:"machine:mock-policy"}]});
  }
  const outline=(object,labelId="",overrides)=>({id:object.id,labelId,geometry:{type:"Polygon",coordinates:[[...object.ring,object.ring[0]].map(([x,y])=>[x/px,y/px])]},properties:{addr:{objectId:object.id,layer:"model",kind:object.kind,label:object.label,status:object.status,source:object.source,geometry_reviewed:object.geometry_reviewed,...(overrides && {overrides,removedFields:[]})}}});
  const sceneItem=(projectId,made,more={})=>({id:"addr-scene-"+made.id,projectId,adapter:"addr-scene",title:"MOCK "+made.home.address,status:"unreviewed",tags:["mock"],notes:"",
    source:{sceneId:made.id,image:made.picture,model:made.model,modelSignature:made.snapshot.model_signature,imageSha256:made.picture.sha256,width:px,height:px,...more.source},metadata:{origin:"mock",addr:{note:"Mock scene, drawn by scripts/mock",...more.addr}},
    annotations:more.annotations ?? made.objects.map(o=>outline(o,projectId+"-kind-"+o.kind))});
  const kinds={"kind-building":["Buildings","#67d7e7"],"kind-tree":["Trees","#8ce2ba"],"kind-car":["Cars","#ffadbc"],"kind-vegetation":["Vegetation","#b4d68b"]},scenes="mock-3-scenes";
  await project(scenes,"MOCK scenes","Drawn aerials with a made-up model’s outlines, and a person’s answers to some of them.",kinds);
  const busy=house.filter(h=>h.shed && h.trees.length>1),first=await scene(busy[0],"mock-scene-1");
  const evidence=await work.asset({schema:"mock",objects:first.objects.map((o,n)=>({id:o.id,band:["low","medium","high"][n%3],score:o.score,reasons:["Mock evidence, made up."]}))}),notes=await work.asset(Buffer.from("Mock notes on this scene. Nothing here was measured.\n"),"text/plain");
  name("scene-full",await steps(sceneItem(scenes,first,{source:{review:await reviewed(first),confidence:evidence,analysisRefs:[{title:"Mock notes",path:"mock/notes.txt",kind:"notes",ref:notes}]}}),[[12,{}],[10,{status:"in_review",notes:"The shed needs another look."}],
    [9,review("needs_adjustment","The shed’s outline stops short of its roof.",{annotationId:"shed"})],[8,review("approved","The house outline follows its eaves.",{annotationId:"house"})]]));
  const second=await scene(busy[1],"mock-scene-2");
  name("scene-model",await save(sceneItem(scenes,second),11));
  // A person's own changes on top of the model, kept apart from it.
  const third=await scene(busy[2],"mock-scene-3"),roof=third.objects[0],wider=roof.ring.map(([x,y],n)=>[x+(n===1 || n===2 ? 12 : 0),y]);
  name("scene-edited",await steps(sceneItem(scenes,third),[[13,{}],[7,item=>save({...item,status:"in_review",annotations:item.annotations.map(m=>m.id==="house" ? outline({...roof,ring:wider},m.labelId,{ring:wider,label:"House and porch",notes:"Widened to take in the porch.",status:"needs_adjustment",geometry_reviewed:false}) : m.id==="car" ? {...m,properties:{addr:{...m.properties.addr,overrides:{status:"rejected",notes:"It’s a trailer."},removedFields:[]}}} : m)},7)]]));
  const stale=await scene(busy[3],"mock-scene-4");
  name("scene-stale",await save(sceneItem(scenes,stale,{source:{review:await reviewed(stale,sha("an earlier model"))}}),16));
  const lost=await scene(busy[4],"mock-scene-5");
  name("scene-lost",await save(sceneItem(scenes,lost,{source:{model:{...lost.model,sha256:sha("lost"),url:"/api/v1/assets/"+sha("lost")}}}),16));

  // A queue of an assistant's proposals. A project whose ID ends in -review is answered one outline at a time.
  const queue="mock-4-scenes-review";
  await project(queue,"MOCK proposals to answer","An assistant’s made-up proposals. Each asks one question.",{current:["CURRENT","#64748b"],proposed:["PROPOSED","#e11d48"],joined:["JOINED","#7c3aed"],piece:["PIECE","#0891b2"],veg:["VEGETATION","#059669"]});
  const suggest=(name,change)=>({thing,model,local,h})=>{const [x,y,w,l]=change(h);return thing(name,"building",name.toUpperCase(),local(x,y,w,l),model(w,l,h.height),{source:"agent-proposal:mock",status:"candidate"});};
  const plants=["grass? · 0001","hedge? · 0002","tree or shrub? · 0003","type? · 0004"].map((label,n)=>({thing,model,local,cx,cy})=>thing("veg-"+n,"vegetation",label,local(cx-8+n*4,cy+10,3,2.4),model(3,2.4,.6,{color:"#7da05c"})));
  const asked=async (home,id,family,proposals,wanted,title,more={})=>{
    const made=await scene(home,id,{proposals}),label={house:"current",proposed:"proposed",joined:"joined",shed:"piece"};
    return {...sceneItem(queue,made,{addr:{family,...more},annotations:made.objects.filter(o=>wanted.includes(o.id)).map(o=>outline(o,queue+"-"+(label[o.id] ?? "veg")))}),title:"MOCK "+title,tags:["mock","family:"+family]};
  };
  const cut=suggest("proposed",h=>[h.x,h.y,h.w,h.h*.6]),shadow=suggest("proposed",h=>[h.x+.8,h.y,h.w-.8,h.h]),join=suggest("joined",h=>[h.x,h.y,h.w+2,h.h]),said=(id,status,done)=>item=>({annotations:item.annotations.map(m=>m.id===id ? {...m,properties:{addr:{...m.properties.addr,overrides:{status,geometry_reviewed:done},removedFields:[]}}} : m)});
  name("queue-shadow",await save(await asked(busy[5],"mock-ask-1","shadow",[shadow],["house","proposed"],"shadow taken for roof"),3));
  name("queue-cut",await save(await asked(busy[6],"mock-ask-2","cut",[cut],["house","proposed"],"two roofs drawn as one"),3));
  name("queue-join",await save(await asked(busy[7],"mock-ask-3","join",[join],["house","shed","joined"],"one roof drawn as two",{wholeRoof:true}),3));
  name("queue-plants",await save(await asked(busy[8],"mock-ask-4","veg",plants,["veg-0","veg-1","veg-2","veg-3"],"what is growing here"),3));
  for (const [n,[status,done,key]] of [["confirmed",true,"right"],["needs_adjustment",false,"partly"],["rejected",false,"wrong"]].entries()) {
    const start=await save(await asked(busy[9+n],"mock-ask-"+(5+n),"shadow",[shadow],["house","proposed"],"already answered, "+key),6);
    name("queue-"+key,await save({...start,status:"in_review",...said("proposed",status,done)(start)},2));
  }

  // A report on a whole dataset.
  const report="mock-5-report",bands=["low","medium","high","unassessed"],statuses=["candidate","confirmed","needs_adjustment"],wanted=homes.filter(h=>h.house && !h.unit),file=ref=>({path:ref[0],...ref[1]});
  const roofs={type:"FeatureCollection",features:wanted.map((h,n)=>({type:"Feature",geometry:{type:"Polygon",coordinates:[h.house.ring]},properties:{key:"mock/"+h.id,scene_id:"mock-scene-"+(1+n%3),object_id:"house",band:bands[n%4],label:h.address.split(",")[0],review_status:statuses[n%3],area_m2:h.house.area,detector_score:+roll.between(.4,.98).toFixed(2)}}))};
  const count=(list,of)=>Object.fromEntries(list.map((k,n)=>[k,of.filter((_,i)=>i%list.length===n).length]));
  const [w,s,e,n]=world.bounds,edge={type:"FeatureCollection",features:[{type:"Feature",properties:{},geometry:{type:"Polygon",coordinates:[[[w,s],[e,s],[e,n],[w,n],[w,s]]]}}]};
  const queueRows=Array.from({length:130},(_,i)=>({id:"mock-tile-"+String(i+1).padStart(3,"0"),order:i+1,status:i%29===7 ? "failed" : i%17===3 ? "pending" : "complete",objects:{building:roll.whole(0,30),tree:roll.whole(0,40)},confidence:{low:roll.whole(0,9),medium:roll.whole(0,9),high:roll.whole(0,12)},elapsed_seconds:roll.whole(20,400),attempts:i%29===7 ? 3 : 1,error:i%29===7 ? "Mock failure: the picture could not be read." : null}));
  const summary=await work.asset({counts:count(bands,wanted),featureCount:wanted.length,fetched_at:Math.floor(Date.parse(world.daysAgo(5))/1000),duplicates:4,objects:{building:wanted.length,tree:214,car:31},calibration:{eligible_validation_layers:3,minimum_groups:20,target:"mock target",method:"mock method"},queue:queueRows,
    suburb:{status:"complete",run:"mock-run-1",total:queueRows.length,bounds:world.bounds,boundary:edge,coverage:edge,counts:{complete:118,failed:5,pending:7}},scanSummary:{counts:count(bands,wanted),objects:{building:wanted.length}},address_counts:{matched:wanted.length-9,unmatched:9}});
  const mapRef=await work.asset(roofs,"application/geo+json"),overview=await work.asset({...roofs,features:roofs.features.map((f,i)=>i%11 ? f : {...f,properties:{...f.properties,hidden_overlaps:[{scene_id:"mock-scene-2",object_id:"house",band:"medium",iou:.71}]}})},"application/geo+json");
  const manifest=await work.asset({schemaVersion:1,snapshotId:"mock-snapshot-1",excluded:["Nothing real was ever here."],files:[["mock/summary.json",summary],["mock/map.geojson",mapRef],["mock/notes.txt",notes],...Array.from({length:120},(_,i)=>["mock/copies/notes-"+(i+1)+".txt",notes])].map(file)});
  await project(report,"MOCK dataset report","A made-up run over the mock streets.");
  name("report-full",await save({id:"mock-report-1",projectId:report,adapter:"addr-report",title:"MOCK Mooroolbark report",status:"unreviewed",tags:["mock"],notes:"",annotations:[],metadata:{origin:"mock",scope:"Mock streets only"},source:{manifest,summary,map:mapRef,overview,sceneItems:Object.fromEntries([1,2,3].map(i=>["mock-scene-"+i,"addr-scene-mock-scene-"+i])),analysisRefs:[{title:"Mock notes",path:"mock/notes.txt",ref:notes}]}},5));
  name("report-lost",await save({id:"mock-report-2",projectId:report,adapter:"addr-report",title:"MOCK report whose summary is lost",status:"unreviewed",tags:["mock"],notes:"",annotations:[],metadata:{origin:"mock"},source:{manifest,summary:{sha256:sha("lost summary"),url:"/api/v1/assets/"+sha("lost summary")}}},5));

  await project("mock-6-empty","MOCK project with nothing in it","");
  // Several hundred items on a handful of pictures.
  const many="mock-7-many",sheets=[];
  for (let i=0;i<6;i++) sheets.push(image(await picture(320,240,["#7c8f66","#8d8f96","#9c5b48","#c9b8a6","#5b7486","#54433a"][i],`<circle cx="${60+i*36}" cy="110" r="46" fill="#fff" fill-opacity=".25"/>`),320,240));
  await project(many,"MOCK project with several hundred pictures","For the list, its search and its tags.",{thing:["Something","#2563eb"]});
  for (let i=0;i<420;i++) {
    const start=await save({id:"mock-many-"+String(i+1).padStart(3,"0"),projectId:many,adapter:"image",title:`MOCK picture ${i+1} of 420, ${world.streets[i%7].toLowerCase()}`,source:sheets[i%6],status:"unreviewed",tags:["mock-set",["roof","tree","road"][i%3],...(i%50===0 ? ["rare"] : [])],notes:"",metadata:{origin:"mock"},annotations:i%4 ? [point("a",.3+(i%5)*.1,.5,many+"-thing")] : []},30-i%25);
    if (i%5===1) await save({...start,status:"in_review"},4);
  }
  const long="mock-8-long";
  await project(long,"MOCK project with a name that is far too long for the box it is chosen from, which a person might still type if nothing stops them, and which has to be cut somewhere","MOCK. "+words("A long mock description that nobody will read to its end.",50));
  await save({id:"mock-long-1",projectId:long,adapter:"map",title:"MOCK only item",source:{center:at(0,0),zoom:16},status:"unreviewed",tags:[],notes:"",metadata:{},annotations:[]},40);
  return {cited};
}
