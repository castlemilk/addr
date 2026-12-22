// New locations in held-out ACT windows. Crop the original bytes with no scaling.
const fs = require("node:fs")
const sharp = require("sharp")
const sha = data => require("node:crypto").createHash("sha256").update(data).digest("hex")
const dir = ".run/roof-model-loop/eave-pairs"
const read = file => JSON.parse(fs.readFileSync(file))
function put(file, data) {
  if (!fs.existsSync(file)) fs.writeFileSync(file, data, {flag: "wx"})
  if (sha(data) !== sha(fs.readFileSync(file))) throw Error("Drift " + file)
}
async function run() {
  if (process.argv.includes("--blind")) {
    fs.mkdirSync(dir+"/anonymous", {recursive:true})
    for (const item of read(dir+"/selected.json")) {
      if (!item.code) continue
      const data = await sharp(item.file).extract(item.crop).png().toBuffer()
      put(dir+"/anonymous/"+item.code+".png", data)
    }
    return
  }
  const parent = read("docs/roof-model-loops/eave-observer/catalog.json")
  const output = {}
  fs.mkdirSync(dir+"/act",{recursive:true})
  for (const [k,r] of Object.entries(parent)) {
    if (r.role !== "check") continue
    const bytes=fs.readFileSync(r.file)
    if(sha(bytes)!==r.source) throw Error(k)
    for(const start of [0,2472]){
      const crop={top:start,left:2472-start,width:1152,height:1152}
      const image=await sharp(bytes).extract(crop).png().toBuffer()
      const id=k+(start?"-sw":"-ne"), photo=dir+"/act/"+id+".png"
      put(photo,image)
      output[id]={...r,crop,photo,sha:sha(image)}
    }
  }
  if(Object.keys(output).length!==48) throw Error("Wrong split")
  put(dir+"/catalog.json",JSON.stringify(output,null,2))
}
run().catch(e=>{console.error(e);process.exitCode=1})
