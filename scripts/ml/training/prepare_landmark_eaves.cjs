// Disjoint ACT patches. No image filtering, scaling, or super-resolution.
const fs=require('fs'),sharp=require('sharp'),crypto=require('crypto')
const u='.run/roof-model-loop/landmark-eaves'
const read=p=>JSON.parse(fs.readFileSync(p))
const sha=b=>crypto.createHash('sha256').update(b).digest('hex')
function put(f,b){
 if(!fs.existsSync(f))fs.writeFileSync(f,b,{flag:'wx'})
 if(sha(fs.readFileSync(f))!==sha(b))throw Error('drift '+f)
}
async function extract(){
 fs.mkdirSync(u+'/act',{recursive:true})
 const out={}
 for(const [key,r] of Object.entries(read('docs/roof-model-loops/eave-observer/catalog.json'))){
 const src=fs.readFileSync(r.file)
 if(sha(src)!==r.source)throw Error(key)
 const role=r.role
 const positions=role==='train'?[[0,0],[2472,2472]]:[[1236,0]]
 for(const [left,top] of positions){
 const crop={left,top,width:1152,height:1152},k=key+'-'+left+'-'+top
 const image=await sharp(src).extract(crop).png().toBuffer()
 const photo=u+'/act/'+k+'.png'
 put(photo,image)
 out[k]={...r,photo,sha:sha(image),crop}
 }}
 put(u+'/catalog.json',JSON.stringify(out,null,2))
 console.log(Object.keys(out).length)
}
extract().catch(e=>{console.error(e);process.exitCode=1})
