// Independent JavaScript implementation must recover the original Python forecast.
const assert=require("node:assert/strict");
const f=require("../results/study/forecast.json");
require("./data.js");
require("./planner.js");
const {plan,evidence,median}=globalThis.CarrierPlanner;
for (const row of f.links) {
  for (const goal of ["time","money"]) {
    const r=row.options[goal];
    for (const base of ["single","serial","adamw"]) {
      const got=plan(row.link,goal,base);
      const pred=base==="single"?r:r["vs_"+base];
      assert.ok(Math.abs(pred.speedup-got.speed)<1e-10,row.link.name);
      assert.ok(Math.abs(pred.cost_ratio-got.ratio)<1e-9,row.link.name);
      assert.ok(Math.abs(r.us-got.us)<1e-6);
      assert.equal(got.stages.reduce((a,b)=>a+b.n,0),study.n);
      assert.ok(Math.abs(got.bytes-r.schedule.payload)<1e-7);
    }
  }
  if(Object.keys(study.results).length) {
    for(const target of [f.target,f.secondary]) {
      const results=evidence(row.link.name,target,"single");
      assert.equal(results.length,15);
      assert.equal(results.find(x=>x.name==="single").speed,1);
    }
  }
}
assert.equal(median([]),null);
assert.equal(median([1,3,5,2]),2.5);
console.log("Passed",f.links.length*6,"frozen decision comparisons");
