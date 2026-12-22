import assert from "node:assert/strict";

// Exercise the same roof from the district map and from an address. Compare
// what is shown with raw histogram bins, without using the UI's ranking code.
export async function verifyRoofSun({tab,cam,get,go,wait,shown,action,click,read,download,shot,params,byName,frame}) {
  const study="[data-roof-light]",map="main [data-facet]",value="[data-sun-total]";
  const at=selector=>tab.$eval(selector,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  const model="/properties/"+cam+"/model";
  const {sunlight}=await get(model+"?includeSun=true");
  const total=async (season="winter",min=4,trees=true)=>{
    const area=sunlight.facets.reduce((n,f)=>n+f[season][trees ? "areaM2" : "withoutTreesM2"]
      .reduce((sum,a,index)=>index/2>=min ? sum+a : sum,0),0);
    await shown(value,area.toLocaleString("en-AU",{maximumFractionDigits:1})+" m²");
    if (sunlight.sampleMinutes) {
      const edges=await tab.$$eval("[data-sun-band] b",nodes=>nodes.map(n=>n.textContent));
      assert.equal(edges.length,min===9 ? 2 : 3);
      for (let i=0;i<edges.length;i++) {
        const threshold=min*2+i-1;
        const amount=sunlight.facets.reduce((n,f)=>n+f[season][trees?"areaM2":"withoutTreesM2"].slice(threshold).reduce((a,b)=>a+b),0);
        assert.equal(edges[i],amount.toLocaleString("en-AU",{maximumFractionDigits:1})+" m²");
      }
    }
    assert.equal(await tab.$eval(study,e=>e.dataset.roofLight),season);
    assert.equal(await tab.$eval(study,e=>e.dataset.trees),String(trees));
    return area;
  };
  const fills=selector=>tab.$$eval(selector+" path",paths=>paths.map(p=>p.getAttribute("fill")));
  const first="/explore?view=sites&site="+cam+"&detail=roof&focus=site";
  await go(first);
  await wait('select[aria-label="Roof facet"]');
  await tab.select('select[aria-label="Roof facet"]',"10");

  let calls=0;
  const requests=req=>{
    const u=new URL(req.url());
    if (u.pathname==="/api/v1"+model && u.searchParams.has("includeSun")) calls++;
  };
  tab.on("request",requests);
  await action("Sunlight");
  const winter=await total();
  await wait(map+'[data-facet="10"]');
  assert.equal(await tab.$$(study+" tbody tr").then(rows=>rows.length),11);
  assert.match(await read(study),/Facet 11\b/);
  assert.match(await read(study),/4.1 m² of 10 m²/);
  const earlier=await fills(map);
  assert.equal(earlier.length,sunlight.facets.length);
  assert.deepEqual(earlier,await fills(study+" svg[role=img]"));
  await shot("sunlight");
  await action("15 Jan");
  assert(await total("summer")>winter);
  assert.notDeepEqual(await fills(map),earlier);
  await action("15 July");
  await byName(study+" label","Include tree crowns");
  const clear=await total("winter",4,false);
  assert(clear>winter);
  await tab.focus(study+' input[type=range]');
  await tab.keyboard.press("ArrowRight");
  await total("winter",5,false);
  await tab.keyboard.press("ArrowRight");
  assert(await total("winter",6,false)<clear);
  await click(study+' button[aria-label="Inspect facet 1"]');
  await wait(map+'[data-facet="0"]');
  await byName(study+" thead button","Mean");
  const ordered=await tab.$$eval(study+" tbody tr",rows=>rows.map(row=>parseFloat(row.cells[3].innerText)));
  assert.deepEqual(ordered,ordered.toSorted((a,b)=>b-a));
  assert.equal(calls,1,"local settings must reuse the paired histograms");
  tab.off("request",requests);
  await shot("sunlight-ranking");
  const csv=await download("Sunlight CSV","addr-roof-sun-"+cam+".csv");
  const lines=csv.trim().split(/\r?\n/);
  assert.equal(lines.length,12);
  assert.match(lines[0],/jul15_no_trees_mean_h/);
  assert(lines.at(-1).includes(String(sunlight.facets.at(-1).winter.withoutTreesHours)));
  assert(lines.at(-1).includes('"15 July","excluded",6,'));
  assert(lines.at(-1).includes("Vicmap"));
  await tab.reload({waitUntil:"domcontentloaded"});
  await total("winter",6,false);
  await wait(map);
  await byName("[data-site] label","Show roof facets on the map");
  assert.equal(await tab.$(map),null);
  await byName("[data-site] label","Show roof facets on the map");
  await wait(map);
  await byName("[data-site] a","Open property",true);
  const property='[data-property-evidence="roof"]';
  await wait(property);
  await total("winter",6,false);
  const aerial='[data-sun-facet]';
  await wait('.ex-plan[data-photo=true] '+aerial);
  await at(".ex-plan");
  await frame();
  const coverage=await tab.$eval(aerial,group=>{
    const outline=document.querySelector('.ex-mark[data-kind=primary] .ex-shape');
    const paths=Array.from(group.querySelectorAll("path"));
    const {x,y,width,height}=outline.getBBox();
    const matrix=group.getScreenCTM().inverse().multiply(outline.getScreenCTM());
    let mismatch=0,inside=0,point;
    for (let u=x-.123;u<x+width+.25;u+=.25) for(let v=y-.112;v<y+height+.25;v+=.25) {
      const local=new DOMPoint(u,v),p=local.matrixTransform(matrix);
      const hit=paths.findIndex(path=>path.isPointInFill(p));
      if (outline.isPointInFill(local)!==(hit>=0)) mismatch++;
      if (hit>=0) inside++;
      if (hit===10) {
        const screen=p.matrixTransform(group.getScreenCTM());
        if (!point && document.elementFromPoint(screen.x,screen.y)===paths[10]) point=[screen.x,screen.y];
      }
    }
    return {mismatch,inside,point};
  });
  assert(coverage.inside>5000 && coverage.point,JSON.stringify(coverage));
  assert.equal(coverage.mismatch,0,"The projected roof must agree with the saved outline");
  console.log("Aerial comparison at 25 cm spacing",coverage.inside,"inside",coverage.mismatch,"mismatches");
  await tab.mouse.click(...coverage.point);
  await wait('[data-sun-facet="10"]');
  await shown(study,"Facet 11");
  await shot("sunlight-aerial");
  await click('button[aria-label="Zoom in"]');
  await byName(".ex-tools button","Plan");
  await wait('.ex-plan[data-photo=false] [data-sun-facet="10"]');
  await shot("sunlight-plan");
  await click(".ex-cover input");
  assert.equal(await tab.$(aerial),null);
  await click(".ex-cover input");
  await wait('[data-sun-facet="10"]');
  await click(".ex-tag");
  await at(study);
  await shot("sunlight-property");
  await tab.reload({waitUntil:"domcontentloaded"});
  await wait('[data-sun-facet="10"]');
  assert.equal(params().get("roofFacet"),cam+":11");
  await click(".ex-access summary");
  await tab.select('select[aria-label="Property data"]',"sunlight");
  await shown(".ex-access code","/model?includeSun=true");
  await byName(".ex-access button","Connect");
  await shown(".ex-access code",'"includeSun":true');
  await byName(".ex-access button","MCP");
  await shown(".ex-access code","include_sun");
  assert.deepEqual(JSON.parse(await read(".ex-access code")),{name:"get_property_model",arguments:{key:cam,include_sun:true}});
  await action("15 Jan");
  await byName(property+" a","View in site explorer",true);
  await wait("[data-site]");
  await total("summer",6,false);
  assert.equal(params().get("site"),cam);
  await wait(map+'[data-facet="10"]');
  for (const width of [390,320]) {
    await tab.setViewport({width,height:810,isMobile:true,hasTouch:true});
    await total("summer",6,false);
    await at(study+" svg[role=img]");
    await shot("sunlight-"+width);
    assert(await tab.$eval(study,el=>el.scrollWidth<=el.clientWidth+1));
    await click(study+' button[aria-label="Inspect facet 1"]');
    await wait(map+'[data-facet="0"]');
    await click(study+' button[aria-label="Inspect facet 11"]');
    await wait(map+'[data-facet="10"]');
    await shot("sunlight-facets-"+width);
  }
  await go("/explore?view=sites&site=28374&detail=roof&focus=site&roofStudy=sun");
  await shown("[data-site]","There is no complete terrain grid");
  assert.equal(await tab.$(value),null);
  assert.equal(await tab.$(map),null);
  await at("[data-site] [role=status]");
  await shot("sunlight-unknown");
  await action("Rainfall");
  await wait('select[aria-label="Roof facet"]');
  await wait(map);
  await tab.setViewport({width:1440,height:960,isMobile:false,hasTouch:false});
  const hold=Promise.withResolvers();
  const fail=async req=>{
    const u=new URL(req.url());
    if (u.pathname!=="/api/v1"+model || !u.searchParams.has("includeSun")) return req.continue();
    await hold.promise;
    return req.respond({status:503,contentType:"application/json",body:'{"message":"Test outage"}'});
  };
  await tab.setRequestInterception(true);
  tab.on("request",fail);
  try {
    await go(first+"&roofStudy=sun");
    await shown("[data-site]","Checking direct sun");
    assert.equal(await tab.$(value),null);
    await shot("sunlight-loading");
    hold.resolve();
    await shown("[data-site]","Retry");
    assert.equal(await tab.$(value),null);
    await shot("sunlight-retry");
  } finally {
    hold.resolve();
    tab.off("request",fail);
    await tab.setRequestInterception(false);
  }
  await action("Retry");
  await total();
  await frame();
  assert.deepEqual(await fills(map),earlier);
  console.log("Verified paired roof sun totals, facet picks, dates, CSV, method links, reload, mobile, unavailable and retry.");
}
