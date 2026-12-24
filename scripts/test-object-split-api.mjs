/** Disposable scene: run the installed MCP helper/official SDK and canonical API without touching real reviews. */
import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile,cp,rm} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import path from 'node:path';
import { needsData } from './needs-data.mjs';

needsData('data/scenes/roof_training_250-29790/latest.json');
const base=process.env.APP_URL||'http://localhost:3008',stamp=Date.now(),id=`qa_object_split_${stamp}`,folder=`data/scenes/${id}`,source='data/scenes/roof_training_250-29790';
const out=path.resolve(process.env.SPLIT_QA_OUT||`/private/tmp/addr-object-split-${stamp}`),previews=new Set(),operations=[];
const model=JSON.parse(await readFile(`${source}/latest.json`,'utf8'));
const template=structuredClone(model.objects.find(o=>o.kind==='building'));
for(const key of ['roof_annotation','roof_feedback','roof_line_edits','roof_lines','roof_parts','roof_type','roof_geometry_note','roof_geometry_source','group_id','parent_id','address_id','structure_kind','provenance','fieldwork_import','replaces','clipped_by_frame','boundary_refinement'])delete template[key];
Object.assign(template,{id:'physical_parent',label:'Disposable fixture physical parent',ring:[[20,20],[450,20],[450,450],[20,450]],holes:[],status:'candidate',geometry_reviewed:false});template.model.height_verified=false;
const tree={...structuredClone(template),id:'tree',kind:'tree',label:'Disposable canopy partition fixture',parent_id:'physical_parent',ring:[[100,100],[200,100],[200,200],[100,200]],boundary_refinement:{raw_mask_polygon:[[100,100],[200,100],[200,200],[100,200]],source:'fixture'},visibility:'occluded',model:{...template.model,height_source:'class-prior',height_m:9,tree:{crown_profile:'rounded',crown_base_ratio:.3}}};
const vegetation={...structuredClone(template),id:'vegetation',kind:'vegetation',label:'Disposable low vegetation fixture',group_id:'collection',ring:[[250,250],[350,250],[350,350],[250,350]]};
const human={...structuredClone(template),id:'human',status:'confirmed',geometry_reviewed:true,notes:'Retain unrelated human review and pending import',fieldwork_import:{pending:true,origin:'http://example.test',projectId:'fixture',itemId:'human',revision:1,cursor:'1'},provenance:{source:'human:fixture',human_confirmed:true}};
model.id=id;model.title='Disposable object split verification';model.objects=[template,tree,vegetation,human];model.groups=[{id:'collection',label:'Existing flat collection'}];
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const shape=(x1,y1,x2,y2)=>({ring:[[x1,y1],[x2,y1],[x2,y2],[x1,y2]],holes:[]});
const treeParts=[{key:'west',label:'Visible crown patch hypothesis',outline_pixels:shape(100,100,150,200)},{key:'east',label:'Explicit unresolved crown remainder',outline_pixels:shape(150,100,200,200),role:'unresolved-residual'}];
const saved=async()=>JSON.parse(await readFile(`${folder}/review.json`,'utf8'));
const post=body=>fetch(`${base}/api/scenes/object-split`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const feedback=async objectId=>{const response=await fetch(`${base}/api/scenes/object-feedback?id=${id}&object=${objectId}`);assert.equal(response.status,200,await response.clone().text());return response.json();};
const excludedMetrics=['width_m','length_m','area_m2','rotation_deg','footprint_area_px'];
const stable=object=>{const value=structuredClone(object);for(const field of excludedMetrics)delete value.model[field];return value;};
async function call(tool,args){const arg=path.join(out,`${operations.length}-${tool}-arguments.json`);await writeFile(arg,JSON.stringify(args));
 const text=execFileSync('scripts/ml/.venv/bin/python',['.opencode/skills/addr-roof-tracing/scripts/mcp_call.py',tool,'--arguments-file',arg,'--out-dir',out],{cwd:process.cwd(),env:{...process.env,ADDR_APP_URL:base},timeout:60000,encoding:'utf8'});
 const receipt=JSON.parse(text),data=JSON.parse(await readFile(receipt.response,'utf8'));operations.push({tool,receipt:receipt.response,images:receipt.images});if(data.payload.preview_id)previews.add(data.payload.preview_id);return {packet:data.payload,receipt};}
await mkdir(out,{recursive:true});await mkdir(folder);await writeFile(`${folder}/latest.json`,JSON.stringify(model));await cp(`${source}/${model.image_sha256}.png`,`${folder}/${model.image_sha256}.png`);
const modelBytes=await readFile(`${folder}/latest.json`),imageBytes=await readFile(`${folder}/${model.image_sha256}.png`);
try{
 const first=await call('preview_object_split',{scene_id:id,object_id:'tree',children:treeParts,group_label:'Jardin 🌳',notes:'DISPOSABLE QA: geometry is a fixture, not a real roof/crown review',uncertainty:'Patch seams are hypotheses; no individual tree or subtype claim'});
 const preview=first.packet;assert.equal(preview.can_apply,true);assert.equal(preview.inherited_group_id,null);assert.equal(preview.binding.revision,0);assert.equal(preview.children[1].role,'unresolved-residual');assert(first.receipt.images.length>0);
 const manifest=JSON.parse(await readFile(preview.paths.manifest,'utf8'));assert.equal(Object.keys(manifest.content.binding.outline_pixels)[0],'holes');assert.equal(manifest.content.coverage.missing_area_px,0);
 await call('inspect_object_split',{preview_id:preview.preview_id});await call('inspect_object_split',{preview_id:preview.preview_id,child_key:'west',edge_index:1});await call('inspect_object_split',{preview_id:preview.preview_id,child_key:'east',edge_index:3});
 let response=await post({preview_id:preview.preview_id,children:treeParts});assert.equal(response.status,400,await response.clone().text());
 const applied=(await call('apply_object_split',{preview_id:preview.preview_id})).packet;assert.equal(applied.revision,1);assert.equal(applied.source_object.status,'superseded');assert.equal(applied.source_object.boundary_refinement.source,'fixture');assert.equal(applied.group.label,'Jardin 🌳');
 const [west,east]=applied.children;assert.deepEqual(west.ring,treeParts[0].outline_pixels.ring);assert.deepEqual(east.ring,treeParts[1].outline_pixels.ring);
 for(const child of applied.children){assert.equal(child.kind,'tree');assert.equal(child.geometry_reviewed,false);assert.equal(child.model.height_verified,false);assert.equal(child.model.tree,undefined);assert.equal(child.boundary_refinement,undefined);assert.equal(child.visibility,undefined);assert.equal(child.parent_id,'physical_parent');assert.equal(child.group_id,preview.group.id);assert.equal(child.provenance.tier,'T3');assert.equal(child.provenance.human_confirmed,false);assert.equal(child.provenance.human_approval,false);assert.equal(child.provenance.training_eligible,false);assert.deepEqual(child.derived_from,['tree']);}
 let review=await saved();assert.equal(review.revision,1);assert.equal(review.history.length,0);for(const object of [template,vegetation,human])assert.deepEqual(stable(review.objects.find(o=>o.id===object.id)),stable(object));assert.equal(review.objects.find(o=>o.id==='human').fieldwork_import.pending,true);
 let state=await feedback(west.id);assert.equal(state.objects[0].automated_polygon_edit_allowed,true);assert.equal(state.objects[0].kind,'tree');
 const inspection=(await call('inspect_object_boundary',{scene_id:id,object_id:west.id})).packet;assert.equal(inspection.binding.identity_origin,'saved-review');assert.equal(inspection.binding.object_kind,'tree');assert.equal(inspection.can_apply,true);
 const afterFirst=await readFile(`${folder}/review.json`);response=await post({preview_id:preview.preview_id});assert.equal(response.status,409,await response.clone().text());assert.deepEqual(await readFile(`${folder}/review.json`),afterFirst);
 const correction=(await call('preview_object_polygon',{scene_id:id,object_id:west.id,proposed_outline_pixels:shape(101,100,150,200),notes:'DISPOSABLE QA: audited child outline correction'})).packet;assert.equal(correction.can_apply,true);
 const corrected=(await call('apply_object_polygon',{preview_id:correction.preview_id})).packet;assert.equal(corrected.revision,2);assert.equal(corrected.object.provenance.split_preview_id,preview.preview_id);assert.equal(corrected.object.provenance.source_scene_id,id);
 const again=(await call('inspect_object_boundary',{scene_id:id,object_id:west.id})).packet;assert.equal(again.can_apply,true);assert.equal(again.binding.revision,2);
 const recursive=(await call('preview_object_split',{scene_id:id,object_id:west.id,children:[{key:'north',outline_pixels:shape(101,100,150,150),label:'Northern canopy patch hypothesis'},{key:'south',outline_pixels:shape(101,150,150,200),role:'unresolved-residual',label:'Explicit residual southern patch'}],notes:'DISPOSABLE QA recursive pure partition'})).packet;
 assert.equal(recursive.inherited_group_id,preview.group.id);assert.equal(recursive.group,null);await call('inspect_object_split',{preview_id:recursive.preview_id,child_key:'north',edge_index:2});
 const resplit=(await call('apply_object_split',{preview_id:recursive.preview_id})).packet;assert.equal(resplit.revision,3);for(const child of resplit.children){assert.equal(child.group_id,preview.group.id);assert.deepEqual(child.derived_from,[west.id]);assert.equal((await feedback(child.id)).objects[0].automated_polygon_edit_allowed,true);}
 review=await saved();assert.deepEqual(review.objects.find(o=>o.id==='tree').replacement_ids,[west.id,east.id]);assert.equal(review.objects.find(o=>o.id===west.id).status,'superseded');assert.deepEqual(review.objects.find(o=>o.id===west.id).derived_from,['tree']);assert.equal(review.history.length,2);
 const plants=(await call('preview_object_split',{scene_id:id,object_id:'vegetation',children:[{key:'west',outline_pixels:shape(250,250,300,350),label:'Low plant patch / bush interpretation uncertain'},{key:'east',outline_pixels:shape(300,250,350,350),role:'unresolved-residual'}]})).packet;assert.equal(plants.object_kind,'vegetation');assert.equal(plants.inherited_group_id,'collection');assert.equal(plants.group,null);
 await call('inspect_object_split',{preview_id:plants.preview_id});const plantSaved=(await call('apply_object_split',{preview_id:plants.preview_id})).packet;assert.equal(plantSaved.revision,4);assert(plantSaved.children.every(o=>o.group_id==='collection'&&o.kind==='vegetation'));
 // A normal CMS change invalidates agent draft authorship even with geometry still unchecked.
 review=await saved();const active=resplit.children[0];review.objects.find(o=>o.id===active.id).notes='Human changed this child feedback';
 response=await fetch(`${base}/api/scenes`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id,review})});assert.equal(response.status,200,await response.clone().text());assert.equal((await response.json()).review.revision,5);
 state=await feedback(active.id);assert.equal(state.objects[0].automated_polygon_edit_allowed,false);
 const protectedPacket=(await call('preview_object_split',{scene_id:id,object_id:active.id,children:[{key:'one',outline_pixels:shape(101,100,125,150)},{key:'two',outline_pixels:shape(125,100,150,150)}]})).packet;assert.equal(protectedPacket.can_apply,false);
 const protectedBytes=await readFile(`${folder}/review.json`);response=await post({preview_id:protectedPacket.preview_id});assert.equal(response.status,409);assert.deepEqual(await readFile(`${folder}/review.json`),protectedBytes);
 const imported=(await call('preview_object_split',{scene_id:id,object_id:'human',children:[{key:'one',outline_pixels:shape(20,20,235,450)},{key:'two',outline_pixels:shape(235,20,450,450)}]})).packet;assert.equal(imported.can_apply,false);
 assert.deepEqual(await readFile(`${folder}/latest.json`),modelBytes);assert.deepEqual(await readFile(`${folder}/${model.image_sha256}.png`),imageBytes);review=await saved();assert.deepEqual(stable(review.objects.find(o=>o.id==='human')),stable(human));assert.deepEqual(stable(review.objects.find(o=>o.id==='physical_parent')),stable(template));assert.equal(review.history.length,4);
 const report={ok:true,scene_id:id,fixture_only:true,real_objects_modified:0,source_model_sha256:sha(modelBytes),source_image_sha256:sha(imageBytes),source_bytes_unchanged:true,final_revision:5,history_entries:4,checks:['official SDK helper allowlist and native image blocks','actual sorted Python manifests, ungrouped null and Unicode flat group','pure same-class partition and explicit residual','source history and reciprocal recursive lineage','stable IDs, physical parent and group inheritance','unchecked T3 and no stale raw-mask/3D/visibility authority','split→child inspect→polygon correction→inspect→recursive split','vegetation child labels without class changes','stale replay/body tamper and human/import protections','unrelated human/pending import/source preservation'],operations};
 await writeFile(path.join(out,'verification.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify({ok:true,report:path.join(out,'verification.json'),preview_image:first.receipt.images[0],calls:operations.length}));
}finally{
 await rm(folder,{recursive:true,force:true});
 for(const previewId of previews){await rm(`data/reviews/eyes/object-split/${previewId}`,{recursive:true,force:true});await rm(`data/reviews/eyes/polygon-preview/${previewId}`,{recursive:true,force:true});}
}
