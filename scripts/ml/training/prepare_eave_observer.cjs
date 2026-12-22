// Extract native ACT pixels for model inputs. Never resample or burn in overlays.
const fs = require('node:fs'), crypto = require('node:crypto'), sharp = require('sharp')
const dir = '.run/roof-model-loop/eave-observer'
const archive = 'data/imagery/act-2023-urban-75mm/windows'
const sha = b => crypto.createHash('sha256').update(b).digest('hex')
function store(file, data) {
  if (!fs.existsSync(file)) fs.writeFileSync(file, data, {flag: 'wx'})
  if (sha(fs.readFileSync(file)) !== sha(data)) throw Error(file)
}
async function extract() {
  const packet = process.argv.includes('--blind')
  const out = dir + (packet ? '/anonymous' : '/act')
  fs.mkdirSync(out,{recursive:true})
  const catalog = {}
  const list = packet ? JSON.parse(fs.readFileSync(dir + '/selected.json')).filter(x=>x.code) :
    fs.readdirSync(archive).filter(f=>f.endsWith('.json')).sort()
  for(const row of list) {
    if(packet) {
      const raw = await sharp(row.file).extract(row.crop).png().toBuffer()
      store(out + '/' + row.code + '.png',raw)
      continue
    }
    const input = JSON.parse(fs.readFileSync(archive+'/'+row))
    const file = archive+'/'+input.id+'.png'
    const src = fs.readFileSync(file)
    const m = await sharp(src).metadata()
    if (sha(src)!==input.sha256 || m.width !== 3624 || m.height !== 3624 ||
         Math.abs(input.transform[1]-.075)>1e-7 || Math.abs(input.transform[5]+.075)>1e-7) throw Error(file)
    const crop = {left:1236,top:1236,width:1152,height:1152}
    const bytes = await sharp(src).extract(crop).png().toBuffer()
    const photo = out+'/'+input.id+'.png'
    store(photo,bytes)
    catalog[input.id] = {photo,sha:sha(bytes),role:input.row<=19?'train':'check',crop,file,
                         source:input.sha256,transform:input.transform,g:0.075}
  }
  if(!packet){
    if(Object.keys(catalog).length!==37) throw Error('Archive count changed')
    store(dir+'/catalog.json',JSON.stringify(catalog,null,2))
  }
  console.log('Verified',list.length)
}
extract().catch(e=>{console.error(e);process.exitCode=1})
