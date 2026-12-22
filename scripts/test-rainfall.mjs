// Synthetic Water Data Online archive. Independent of the optional district snapshot.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

export async function testRainfall(lib,frame,event,proposal) {
  const {readRainfall,resolveRainRecord,recordParts,designQuery,recordedRain,runEvent}=lib;
  const root=mkdtempSync(join(tmpdir(),"addr-rain-"));
  const archive=join(root,"rainfall.json"), manifest=join(root,"rainfall.sources.json");
  const site={...frame.site,addresses:[
    {id:100,uuid:"other",lon:145.6,lat:-37.8},
    {id:200,uuid:"second",local:{uuid:"selected"},lon:145.3,lat:-37.8},
  ]};
  const assessment={site,uuid:"selected",release:{version:"release"}};
  const date="2024-01-01",gauge="229249A";
  const checked={
    totalMm:30,quality:10,sumMm:30,readingCount:4,rejected:0,status:"checked",omitted:1,
    amounts:[0,10,10,5,...Array(19).fill(0),5],
    levels:[[1,.04,2],null,[8200,1.87,8],...Array(20).fill(null),[86400,1.87,1]],
  };
  const days={[date]:checked,"2024-01-02":{...checked,quality:140,status:"quality",amounts:[]}};
  const stations=[{id:"228369A",lon:145.6},{id:gauge,lon:145.3}].map(s=>({...s,lat:-37.8,days,name:"Gauge "+s.id}));
  const raw=JSON.stringify({schema:1,stations,periods:[[date,"2024-01-02"]]});
  const sha256=createHash("sha256").update(raw).digest("hex");
  const files=Object.fromEntries([gauge,...["rain","level","total"].map(k=>gauge+"-2024-"+k)].map(name=>
    [name,{url:"https://www.bom.gov.au/waterdata/services?name="+name,sha256}]));
  const put=()=>writeFileSync(manifest,JSON.stringify({sha256,files}));
  const read=(q={})=>readRainfall(assessment,{date,...q},root);
  const resolve=ref=>resolveRainRecord(assessment,ref,root);
  try {
    await assert.rejects(read(),/archive is unavailable/);
    writeFileSync(archive,raw);put();
    const rain=await read({includeMonth:true,includePeaks:true});
    assert.equal(rain.gauge,gauge);
    assert.equal(rain.addressPfi,200);
    assert.equal(rain.gauges[0].distanceM,0);
    assert.ok(rain.gauges[1].distanceM>26000);
    assert.equal(rain.start,"2023-12-31T09:00:00+10:00");
    assert.equal(rain.end,"2024-01-01T09:00:00+10:00");
    assert.equal(rain.hours[14].end,"2024-01-01T00:00:00+10:00");
    assert.equal(rain.hours[1].highM,null);
    assert.equal(rain.hours[23].highAt,rain.end);
    assert.equal(rain.month[0].highAt,"2023-12-31T11:16:40+10:00");
    assert.equal(rain.month[0].levelSamples,11);
    assert.equal(rain.month.length,2);
    const compact=await read();
    assert.equal(compact.month.length,0);
    assert.equal(compact.peaks,undefined);
    const {coverage,days:daily,hours,levels}=rain.peaks;
    assert.deepEqual(coverage,[{year:2024,days:2,checked:1,sampled:2}]);
    assert.deepEqual(daily,[{date,hour:24,at:rain.end,value:30,unit:"mm",status:"checked"}]);
    // The earliest of tied readings wins, even across the calendar year.
    assert.deepEqual(hours,[{date,hour:2,at:"2023-12-31T11:00:00+10:00",value:10,unit:"mm",status:"checked"}]);
    assert.deepEqual(levels.map(l=>[l.date,l.hour,l.status,l.value,l.at]),[
      [date,3,"checked",1.87,"2023-12-31T11:16:40+10:00"],["2024-01-02",3,"quality",1.87,"2024-01-01T11:16:40+10:00"],
    ]);
    assert.equal((await resolve(rain.hours[0].rainRecord)).rainMm,0);
    const ref=rain.hours[23].rainRecord;
    assert.deepEqual(recordParts(ref),{gauge,date,hours:24,version:sha256.slice(0,24)});
    const day=await resolve(ref);
    const {steps,comparisons}=recordedRain(day,frame,event,proposal);
    assert.deepEqual(rain.gauges[0].cumulativeMm,rain.hours.map(h=>h.throughMm));
    assert.equal(comparisons.length,2);
    assert.deepEqual(comparisons[0].balance,steps.at(-1));
    const zero=recordedRain({...day,hours:1},frame,event,proposal);
    assert.ok(zero.comparisons.every(c=>c.balance.throughMm===0 && c.balance.grossL===0));
    assert.equal(zero.comparisons.length,2);
    assert.equal(steps.length,24);
    assert.equal(steps[0].grossL,0);
    assert.equal(steps[1].capturedL,80);
    assert.equal(steps[2].capturedL,160);
    assert.equal(steps[3].capturedL,180);
    assert.equal(steps[3].overflowL,20);
    assert.equal(steps[23].overflowL,60);
    assert.equal(steps[23].existingRunoffL,1960);
    assert.equal(steps[23].proposedRunoffL,1860);
    const patch={type:"garden",retentionMm:32,appliedM2:6};
    for (const step of recordedRain(day,frame,event,proposal,patch).steps) {
      const check=runEvent(frame,undefined,{...event,rainMm:step.throughMm},proposal,undefined,undefined,patch);
      assert.equal(step.proposedRunoffL,check.balance.runoffL);
      assert.equal(step.grossL,step.throughMm*site.lotM2);
    }
    const unsupported={...frame,site:{...site,footprintM2:null}};
    assert.equal(recordedRain(day,unsupported,event).steps.at(-1).existingRunoffL,null);
    const q=designQuery("release",{event,sun:{}},undefined,undefined,undefined,ref);
    assert.equal(q.rainRecord,ref);
    assert.ok(!Object.hasOwn(q,"rainMm"));
    const held=await read({date:"2024-01-02"});
    assert.ok(held.gauges.every(g=>!g.cumulativeMm.length));
    assert.ok(held.hours.every(h=>!h.rainRecord && h.rainMm==null && h.grossL==null));
    await assert.rejects(resolve(ref.replace(date,held.date)),/checked date/);
    for (const value of ["0","00","01","25","12.1","2e1",""]) {
      await assert.rejects(resolve(ref.replace(":24:",":"+value+":")),/rainRecord/);
    }
    await assert.rejects(read({date:"2024-02-31"}),/calendar date/);
    await assert.rejects(read({date:"2024-01-03"}),/outside/);
    await assert.rejects(read({version:"0".repeat(24)}),/archive changed/);
    await assert.rejects(read({gauge:"999999A"}),/Choose a station/);
    await assert.rejects(readRainfall({...assessment,uuid:"unknown"},{date},root),/pin/);
    assert.equal(rain.flow,undefined);
    const flowFile=join(root,"streamflow.json"), flowManifest=join(root,"streamflow.sources.json");
    const flowFiles=Object.fromEntries(["discharge","hourly","daily"].map(name=>[gauge+"-2024-"+name,files[gauge]]));
    const hourly=Array.from({length:24},(_,i)=>({status:"checked",quality:10,meanM3s:i===1 ? 2 : 0}));
    const full={checkedHours:24,status:"checked",quality:10,meanM3s:.083,hours:hourly};
    const partial={...full,checkedHours:23,quality:110,status:"quality",meanM3s:null,
      hours:[{quality:110,status:"quality",meanM3s:null},...hourly.slice(1)]};
    const writeFlow=(lon=145.3)=>{
      const station={id:gauge,lon,lat:-37.8,days:{[date]:full,[held.date]:partial}};
      const rawFlow=JSON.stringify({schema:1,stations:[station]});
      const digest=createHash("sha256").update(rawFlow).digest("hex");
      writeFileSync(flowFile,rawFlow);
      writeFileSync(flowManifest,JSON.stringify({sha256:digest,files:flowFiles}));
      return digest.slice(0,24);
    };
    const version=writeFlow();
    const winter=await read({includePeaks:true});
    assert.equal(winter.flow.version,version);
    assert.equal(winter.flow.checkedDays,1);
    assert.equal(winter.hours[0].flow.start,rain.start);
    assert.equal(winter.hours[0].flow.meanM3s,0);
    assert.equal(winter.hours[15].flow.start,"2024-01-01T00:00:00+10:00");
    assert.equal(winter.hours.at(-1).rainRecord,ref);
    assert.deepEqual(winter.flow.highs,[{date,hour:2,value:2,at:winter.hours[1].end,unit:"m³/s",status:"checked"}]);
    const missed=await read({date:held.date});
    assert.equal(missed.hours[0].flow.status,"quality");
    assert.equal(missed.hours[0].flow.meanM3s,null);
    assert.equal(missed.hours[1].flow.meanM3s,2);
    assert.ok(!missed.flow.highs.length && !missed.hours[1].rainRecord);
    writeFileSync(flowFile,"{}");
    assert.equal((await read()).flow,undefined);
    writeFlow(145.31);
    assert.equal((await read()).flow,undefined);
    rmSync(flowFile);
    assert.equal((await read()).hours.at(-1).rainRecord,ref);
    writeFileSync(archive,raw.replace('"totalMm":30','"totalMm":33'));
    await assert.rejects(read(),/archive is unavailable/);
    writeFileSync(archive,raw);
    assert.equal((await read()).hours.at(-1).throughMm,30);
    files[gauge].url="https://unknown.example/";put();
    await assert.rejects(read(),/could not be verified/);
    rmSync(archive);
    await assert.rejects(read(),/archive is unavailable/);
    console.log("Checked gauges, cumulative storage, missing values and stale records");
  } finally {
    rmSync(root,{recursive:true,force:true});
  }
}
