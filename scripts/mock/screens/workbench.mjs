// The workbench: saved scenes and their editor, review queues, roof review sets, the scan of the district, what was
// learned from reviews and the photographs of other dates. Ids that come from words are worked out the way the
// builders do it, so nothing here has to be copied by hand.
import { sha } from "../world.mjs";

const short=words=>sha("addr mock "+words).slice(0,16),has=(path,...words)=>({path,status:200,has:words}),fails=(path,status,...words)=>({path,status,has:words});
const tile=(x,y)=>`mooroolbark-50011498-17-${x}-${y}`,home=n=>`roof_training_250-${n}`,scenes="data/scenes",scan="data/suburbs/mooroolbark";

/** The scene editor. It is served empty, then reads the list and the scene. */
const scene=(name,id,state,seen,{query="",read=[],reads=[],...more}={})=>({name,path:`/scenes?scene=${id}${query}`,state,needs:`${scenes}/${id}`,text:["Scene review"],
  reads:[has("/api/scenes",id),has(`/api/scenes?id=${id}`,`"id":"${id}"`,...read),...reads],seen,...more});
const processing=(name,query,state,seen,reads=[],more={})=>({name,path:"/scenes/processing"+query,state,needs:scan,text:["Mooroolbark"],reads:[has("/api/scenes/processing?part=summary",'"status":"running"'),...reads],seen,...more});
const roofs=(query,...words)=>has("/api/scenes/processing?part=roofs&page=1&size=50&sort=evidence"+query,...words);
const imagery=(name,id,run,state,seen,read,more={})=>({name,path:`/scenes/imagery?scene=${id}&run=${short("imagery "+run)}`,state,needs:"data/roof-review-loop/multidate/runs",text:["Compare imagery dates"],reads:[has(`/api/scenes/temporal?run=${short("imagery "+run)}`,`"scene_id":"${id}"`,...read)],seen,...more});
const cohort=(name,set,state,seen,read=[],{query="",status=200,...more}={})=>({name,path:`/reviews?cohort=${set}${query}`,state,needs:`data/cohorts/${set}.json`,text:["Roof review"],reads:[{path:`/api/reviews?cohort=${set}`,status,has:read}],seen,...more});
const checkpoint=(name,id,state,seen,read,{status=200,...more}={})=>({name,path:"/queues/checkpoints/"+id,state,needs:"data/references/eyes-checkpoints/"+id,text:["Checkpoint"],reads:[{path:"/api/checkpoints/"+id,status,has:read},has("/api/checkpoints")],seen,...more});

export default [
  // Saved scenes. The first address opens whatever the reviewer had last, or the list.
  {name:"Scenes, none chosen",path:"/scenes",state:"large",needs:scenes,text:["Scene review"],reads:[has("/api/scenes",home(29790),"map-a31010822250fb97")],seen:["Choose a scene","One roof on its own"]},
  scene("Scene with every kind of object",home(29790),"full",["27 MOCKINGBIRD PARADE","Solar arrays1","Skylights3","Chimneys2","72 annotations"],{read:["roof-29790"],reads:[has(`/api/scenes/roof-observations?scene=${home(29790)}&object=roof-29790`,"source_model_sha256")],
    act:[{press:"Compare",seen:"Your edits"},{press:"Edit roof lines",seen:"Roof lines"}]}),
  scene("Scene nobody has reviewed, trees only",home(29790),"partial",["Tree canopy"],{query:"&kind=tree"}),
  scene("Scene with every review status",home(25218),"full",["Needs edit"],{query:"&status=all",read:["superseded","needs_adjustment","redrawn-"]}),
  scene("Scene, objects to fix",home(25218),"partial",["Vehicle"],{query:"&status=needs_adjustment",read:["Vehicle is half under a tree."]}),
  scene("Scene, objects thrown out",home(25218),"partial",["Rejected"],{query:"&status=rejected"}),
  scene("Scene, one object flagged",home(25218),"partial",["Vehicle"],{query:"&status=all&issue=outline"}),
  scene("Scene, a filter with nothing",home(25218),"empty",["0 left"],{query:"&q=zzzznothing"}),
  scene("Scene fully reviewed",home(29501),"empty",["This queue is clear"],{read:['"reviewed_classes":["car"']}),
  scene("Scene fully reviewed, looking back",home(29501),"full",["Building roof"],{query:"&status=confirmed"}),
  scene("Scene with solar reviewed",home(30381),"partial",["Solar"],{query:"&kind=solar_panel&status=all",read:["87074ebbf8c35ad7"]}),
  scene("Scene with a newer photograph",home(29676),"error",["A newer extraction is available.","cannot be carried onto this image","Start from predictions"],{read:['"stale":true']}),
  scene("Scene with a newer model",home(26317),"partial",["A newer extraction is available.","Carry edits forward"],{read:['"stale":true'],act:[{press:"Preview earlier edits",seen:"earlier"}]}),
  scene("Scene with no objects","map-102e9a8088525f6a","empty",["Empty paddock, no objects found","0 annotations"],{read:['"objects":[]']}),
  scene("Scene with one object","map-b81429472231f83e","partial",["One roof on its own","1 annotation"]),
  scene("Scene with two hundred objects","map-a31010822250fb97","large",["Mock map area around the creek","210 annotations"]),
  scene("Scene with very long names","map-"+short("long"),"long",["without ever stopping to wonder","number 1 seen from above behind the second fence"]),
  scene("Scene with a roof line drawn by hand","house-30286","partial",["13 PRETEND PLACE"],{query:"&status=all&object=37ff5c02f77869d5",read:["The ridge stops a little short of the northern wall."]}),
  scene("Scene with two photographs of the same roof","house-29790","full",["27 MOCKINGBIRD PARADE","Aligned"],{reads:[has("/api/scenes/stacks?scene=house-29790",'"status":"available"',"enhanced-median-rgb.png")]}),
  scene("Scene with one other view","house-30286","partial",["Two-view composite"],{query:"&kind=building&status=all",reads:[has("/api/scenes/stacks?scene=house-30286",'"status":"pair"')]}),
  scene("Scene whose other views don't fit","house-31007","partial",["Prediction"],{reads:[has("/api/scenes/stacks?scene=house-31007",'"status":"not_available"')]}),
  scene("Scene planned for one lot","win-69468b2b783cd964","partial",["15 EXAMPLE ROAD"],{read:["frame-cut-window-v1","Planned window for"]}),
  scene("Scene of a whole map square",tile(118442,80417),"large",["tile 17/118442/80417"],{query:"&kind=building&object=44c724fd3480c167",read:["44c724fd3480c167"]}),
  scene("Scene of six joined roofs",tile(118443,80413),"full",["Attached unit"],{query:"&kind=building&status=all&object=324d3af96371f418"}),
  scene("Scene of a trade site",tile(118440,80408),"full",["Shipping container"],{query:"&kind=building&status=all&object=7fdd138f819cb06c",reads:[has(`/api/scenes/address-resolution?scene=${tile(118440,80408)}&object=7fdd138f819cb06c`,"binding")]}),
  {name:"Scene that was never captured",path:"/scenes?scene=does-not-exist",state:"error",needs:scenes,text:["Scene review"],reads:[fails("/api/scenes?id=does-not-exist",404)],seen:["This scene has not been extracted yet."]},
  {name:"Scene from an address with a photograph",path:"/scenes?address=29790",state:"full",needs:scenes,text:["Scene review"],reads:[has("/api/scenes/house?address_id=29790","house-29790")],seen:["27 MOCKINGBIRD PARADE"]},

  // Capturing a new area. The answer to the button is an error here, because the mock has no way out.
  {name:"New scene",path:"/scenes/new",state:"empty",needs:"nothing",text:["Capture a map area"],reads:[],seen:["Capture and find objects"]},
  {name:"New scene, area chosen on the map",path:"/scenes/new?bounds=145.3120,-37.7908,145.3128,-37.7902",state:"full",needs:"nothing",text:["Capture a map area"],reads:[],seen:["Capture and find objects"]},

  // Detector filters.
  {name:"Model candidates",path:"/scenes/candidates",state:"full",needs:"data/training/scene-proposals",text:["Model candidates"],reads:[has("/api/scenes/candidates",'"unavailable":1','"checks":[{',"supplemental_training","rooftop solar array")],
    seen:["1 candidate reports could not be verified","loses matches","Kept, score"],act:[{press:"Inspect lost matches",seen:"Filtered"}]},
  {name:"Model candidates, filtered outlines only",path:"/scenes/candidates?show=filtered",state:"partial",needs:"data/training/scene-proposals",text:["Model candidates"],reads:[has("/api/scenes/candidates")],seen:["Filtered"]},
  {name:"Model candidate that isn't there",path:"/scenes/candidates?candidate=0000000000000000",state:"error",needs:"data/training/scene-proposals",text:["Model candidates"],reads:[fails(`/api/scenes/candidates?candidate=0000000000000000&scene=${home(29501)}`,404)],seen:["Model candidates"]},

  // What the reviews add up to.
  {name:"Training coverage",path:"/scenes/training",state:"full",needs:"data/training/scenes",text:["Training coverage"],reads:[has("/api/scenes/training",'"export_current":true'),has("/api/scenes/roof-training","frozen-weights-report-only","incomplete-visible-evidence","needs-reviewed-labels",'"unavailable":1')],seen:["Coverage by object class","Solar arrays"]},
  {name:"Training coverage, roofs ready to learn from",path:"/scenes/training?kind=building&split=train&work=ready",state:"partial",needs:"data/training/scenes",text:["Training coverage"],reads:[has("/api/scenes/training")],seen:["Mock outskirts, learning area"]},
  {name:"Training coverage, a class with nothing in it",path:"/scenes/training?kind=water&split=unassigned&work=ready",state:"empty",needs:"data/training/scenes",text:["Training coverage"],reads:[has("/api/scenes/training")],seen:["Coverage by object class"]},

  // The scan of the district.
  processing("Processing, every roof","","large",["16 of 149 tiles","1 processing, 3 need retry","Low-evidence roofs"],[roofs("",'"inventory":"ready"','"shared":1','"linked":'),has("/api/scenes/processing?part=hidden-low")]),
  processing("Processing, low-evidence roofs","?band=low","partial",["Low evidence"],[roofs("&band=low",'"band":"low"')]),
  processing("Processing, roofs saved against an old scan","?review=stale","partial",["Feedback needs recovery"],[roofs("&review=stale")]),
  processing("Processing, one roof over two shops","?address=shared","partial",["1 of "],[roofs("&address=shared",'"total":1',"SHOP 1/90 EXAMPLE ROAD")]),
  processing("Processing, addresses to settle","?address=ambiguous","partial",["Needs address review"],[roofs("&address=ambiguous",'"status":"ambiguous"')]),
  processing("Processing, search with nothing","?q=zzzznothing","empty",["0 of "],[roofs("&q=zzzznothing",'"total":0')]),
  processing("Processing, last page","?page=9999","partial",["16 of 149 tiles"]),
  processing("Processing on the map","?view=map","full",["Coverage map","Stronger evidence"]),
  processing("Processing queue, with failures","?view=queue","full",["Failed (3)","Processing (1)","Queued (129)"]),
  processing("Processing queue, a square that failed",`?view=queue&tile=${encodeURIComponent("17/118444/80417")}`,"error",["Failed (3)"]),
  processing("Self-review batch","?view=self-review","full",["9 / 9 roofs checked","Your review shortlist","One roof over many homes","Feedback needs recovery"],[has("/api/scenes/self-review","candidate_ready","no_safe_gain","needs_evidence","skipped","failed","source_changed","feedback_saved")],
    {act:[{press:"The ridge may sit too far east",seen:"What I noticed"},{press:"One roof over many homes",seen:"Roof search by lot"},{press:"Panels may be read as folds",seen:"Rejected hypothesis"},{press:"Half of the roof is missing",seen:"Possible fuller captures"}]}),

  // The same place on other dates.
  {name:"Imagery dates, nothing chosen",path:"/scenes/imagery",state:"empty",needs:"nothing",text:["Imagery dates","Open this view from a scene"],reads:[],seen:["Open this view from a scene"]},
  {name:"Imagery dates, never compared",path:"/scenes/imagery?scene=house-31007",state:"empty",needs:scenes,text:["No imagery comparison has run yet"],reads:[],seen:["Scene house-31007."]},
  imagery("Imagery dates, finished","house-29790","finished","full",["Comparison ready","2 of 3 dates registered","Combined stable detail","Roof proposals","Consistent across dates"],['"status":"complete"','"stale":false'],{act:[{press:"Combined stable detail",seen:"Stable pixels combined"},{press:"Roof proposals",seen:"Experimental roof surfaces"}]}),
  imagery("Imagery dates, model changed since","house-30296","finished, then changed","partial",["The saved model has changed since this comparison."],['"stale":true']),
  imagery("Imagery dates, at work","house-30286","running","partial",["Estimating roofs, trees and solar arrays"],['"status":"running"']),
  imagery("Imagery dates, stopped halfway","house-25822","interrupted","error",["Worker stopped. Run the comparison again to resume."],['"status":"interrupted"']),
  imagery("Imagery dates, failed","house-25833","failed","error",["Mock archive answered with an empty list of dates."],['"status":"failed"']),
  imagery("Imagery dates, no date fits","house-31044","nothing to compare","empty",["No alternate image passed registration","0 of 2 dates registered"],['"status":"needs_evidence"']),
  {name:"Imagery dates, a comparison that isn't there",path:"/scenes/imagery?scene=house-29790&run=0000000000000000",state:"error",needs:scenes,text:["Imagery dates"],reads:[fails("/api/scenes/temporal?run=0000000000000000",404)],seen:["This comparison or image is not available yet."]},

  // Archived photo reviews are tied to the exact photographs they were made on, which the mock can't have.
  {name:"Archived photo review",path:"/scenes/photo-review/wider-roof-validation",state:"error",needs:"docs and the real photographs",status:404,text:["unavailable"],reads:[],seen:["unavailable"]},

  // Queues.
  {name:"Review queues",path:"/queues",state:"full",needs:"data/reviews/eyes",text:["Review queues"],reads:[has("/api/queues/summary","groups_total_by_band"),has("/api/queues/machine-labelled",'"count":90'),has("/api/queues/hidden","cross-capture-v1"),has("/api/queues/calibration?plan="+short("calibration"),"high"),has("/api/checkpoints","CP3-LONG")],seen:["Machine labelled","90 machine-labelled roofs"]},
  {name:"Small roofs",path:"/queues/small-roofs",state:"full",needs:"data/roof-review-loop",text:["Back to queues"],reads:[has("/api/review-progress","computed_at")],seen:["Usable small-roof decisions","Next scenes"]},
  checkpoint("Checkpoint report","CP1","full",["First look at the mock streets","What was checked","Sheds mistaken for houses"],["First look at the mock streets"]),
  checkpoint("Checkpoint report without an address","CP2-CALIB","partial",["How often the high band is right"],["judged by hand"]),
  checkpoint("Checkpoint report, very long","CP3-LONG","long",["Every roof on every mock street","Part 14"],["Part 14"]),
  checkpoint("Checkpoint with no report yet","CP4-UNWRITTEN","empty",["has no REVIEW.md report on this machine"],['"markdown":""']),
  checkpoint("Checkpoint that isn't there","NOPE","error",["That checkpoint is not on this machine."],["That checkpoint is not on this machine."],{status:404}),

  // Roof review sets.
  cohort("Roof reviews, one of each answer","suburban_benchmark","full",["7 of 12 reviewed","Recheck boundary","Roof geometry checks passed","Saved revision history"],["model_signature"],{query:"&id=29790",act:[{press:"Aerial",seen:"Aerial evidence"}]}),
  cohort("Roof review with cuts to remove","suburban_benchmark","partial",["2 rejected cuts","17 SAMPLE STREET"],["The canopy of the big tree"],{query:"&id=900043"}),
  cohort("Roof reviews, a big set","roof_training_250","large",["Roof training set","of 201"],['"total_roofs":201'],{query:"&page=3"}),
  cohort("Roof reviews, needs correction only","roof_training_250","partial",["Needs correction"],['"needs_adjustment"'],{query:"&status=needs_adjustment"}),
  cohort("Roof reviews without photographs","mock_no_photographs","partial",["Unit 1204","1 Nowhere Lane"],['"imagery_available":false',"1 Nowhere Lane"]),
  cohort("Roof reviews, a very long address","mock_no_photographs","long",["Unit 1204"],["The Old Placeholder Woollen Mill"]),
  cohort("Roof reviews, an empty set","mock_nothing_yet","empty",["No captured roofs in this set"],['"entries":[]']),
  cohort("Roof reviews, corrected by staff","crm_corrections","partial",["CRM corrections"],['"boundary_source":"crm"']),
  cohort("Roof reviews, every captured roof","all_roofs","large",["All captured roofs"],["All captured roofs"]),
  cohort("Roof reviews, a set that isn't there","nope","error",["Reviews could not load","not found"],["not found"],{status:404}),
].map(screen=>{const kept={...screen};for (const key of Object.keys(kept)) if (kept[key]===undefined) delete kept[key];return kept;});
