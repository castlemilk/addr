import assert from "node:assert/strict";

// Reconstruct every point using only a saved GET request and its response.
// A raw grid sample can represent a sliver of lot even if its centre is outside.
export async function verifyDesignCells({page,get,click,download}) {
  const url = new URL(await page.$eval('main a[href*="/design?"]',a=>a.href));
  assert.ok(!url.searchParams.has("includeCells"));
  const inputs = Object.fromEntries(url.searchParams);
  url.searchParams.set("includeCells","true");
  const {cells,sitePfi,snapshot,rain,sun} = await get(url);
  const file = JSON.parse(await download("addr-"+sitePfi+"-cells.geojson",()=>click("Export cells")));
  const {areaM2,existing,proposed,shadow,...grid} = cells;
  assert.equal(file.type,"FeatureCollection");
  assert.deepEqual(file.grid,grid);
  assert.deepEqual(Object.fromEntries(Object.entries(file.inputs).map(([k,v])=>[k,String(v)])),inputs);
  assert.doesNotMatch(JSON.stringify(file),/sourceId|utilities|contacts|observations|paths|agentReviews/);
  const valid = areaM2.flatMap((area,i)=>area>0?[i]:[]);
  assert.deepEqual(file.features.map(f=>f.id),valid);
  const close = (a,b,tolerance=1e-6)=>assert.ok(Math.abs(a-b)<tolerance,a+" differs from "+b);
  const classes = {N:"new",T:"treeOnly",B:"terrainOrRoof","?":"baselineUnknown","-":"none"};
  const totals = {existing:0,proposed:0,shadow:0};
  const {origin,cols,step,west,north,metresLon,metresLat,credit} = grid;
  for (const {id:i,geometry,properties:p} of file.features) {
    const col = i%cols, row = Math.floor(i/cols);
    assert.deepEqual([p.sitePfi,p.snapshot,p.credit,p.cell,p.row,p.col],[sitePfi,snapshot,credit,i,row,col]);
    assert.equal(geometry.type,"Point");
    close(geometry.coordinates[0],origin.lon+(west+(col+.5)*step)/metresLon,1e-11);
    close(geometry.coordinates[1],origin.lat+(north-(row+.5)*step)/metresLat,1e-11);
    close(p.areaM2,areaM2[i],1e-10);
    for (const [stage,map] of Object.entries({existing,proposed})) {
      for (const field of ["east","north","leavingL","remainingL"]) {
        const value = p[stage+field[0].toUpperCase()+field.slice(1)];
        if (!map) assert.equal(value,undefined);
        else close(value,map[field][i]);
      }
      if (map) totals[stage] += p[stage+"LeavingL"]+p[stage+"RemainingL"];
    }
    if (shadow) {
      assert.equal(p.shade,classes[shadow.classes[i]]);
      close(p.shadedM2,shadow.shadedM2[i]);
      totals.shadow += p.shadedM2;
    } else assert.equal(p.shade,undefined);
  }
  close(totals.existing,rain.existing.runoffL);
  if (proposed) close(totals.proposed,rain.proposed.runoffL);
  if (shadow) close(totals.shadow,sun.shadowM2);
  console.log("Checked GeoJSON against design API",sitePfi,valid.length,"points",totals);
}
