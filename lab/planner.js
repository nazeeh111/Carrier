/* Each candidate is a measured average over twelve held-back pilot snapshots. */
globalThis.CarrierPlanner = (() => {
  const {model:m,groups,jobs,hits,every} = globalThis.study;
  const bills = (link,us,bytes) => us*(link.first_hour+link.second_hour)/3600 + bytes*link.egress_gb/1000;
  const evalTime = steps => m.validate*(1+Math.floor(steps/every));
  const one = ref => {
    if (ref === "serial") return hits.dense*2*m.half+evalTime(hits.dense);
    if (ref === "adamw") return hits.adamw*(m.full+30)+evalTime(hits.adamw);
    return hits.single*m.full+evalTime(hits.single);
  };

  function plan(link,objective="time",baseline="single",dense=false) {
    const paths = [[{end:0,bytes:0,stages:[]}]];
    for(let r=1;r<=groups.length;r++) {
      const options = [];
      for (const [l,h,method,codec,rounds,maxBytes,bytes] of jobs) {
        if (r!==h || (dense && method!=="dense")) continue;
        const ready = groups[h-1].ready*m.half;
        const duration = codec+rounds*(m.intercept+m.delay*link.latency_us)
                         +m.serialization*maxBytes*.008/link.gbps;
        for (const prev of paths[l]) {
          const start=Math.max(ready,prev.end);
          const stage={l,h,method,ready,start,duration,bytes,rounds,
                       n:groups[l].end-groups[h-1].start};
          options.push({end:start+duration,bytes:prev.bytes+bytes,stages:prev.stages.concat(stage)});
        }
      }
      options.sort((a,b)=>a.end-b.end||a.bytes-b.bytes||a.stages.length-b.stages.length);
      const keep=[];
      for(const opt of options)
        if (!keep.length || opt.bytes<keep[keep.length-1].bytes) keep.push(opt);
      paths.push(keep);
    }
    const last=paths.at(-1);
    const dollars=p=>bills(link,p.end,p.bytes);
    const pick = objective==="time"?last[0]:last.reduce((a,b)=>dollars(b)<dollars(a)?b:a);
    const us=pick.end*hits.dense+evalTime(hits.dense);
    const cost=bills(link,us,pick.bytes*hits.dense);
    const ref=one(baseline);
    return {...pick,us,cost,ref,speed:ref/us,ratio:cost/(ref*link.first_hour/3600)};
  }

  const median = xs => {
    if (!xs.length) return null;
    const sorted=[...xs].sort((a,b)=>a-b);
    return (sorted[Math.floor((xs.length-1)/2)] + sorted[Math.floor(xs.length/2)])/2;
  };

  function evidence(name,target,baseline) {
    const rows=study.results[name+"/"+target];
    if (!rows) return [];
    const control=new Map(rows[baseline].filter(r=>r[1]).map(r=>[r[0],r[2]]));
    return Object.entries(rows).map(([name,runs])=>{
      const done=runs.filter(r=>r[1]!==null);
      const paired=done.filter(r=>control.has(r[0]));
      return {name,hits:done.length,total:runs.length,steps:median(done.map(r=>r[1])),
              ms:median(done.map(r=>r[2]/1000)),cost:median(done.map(r=>r[3]*1e6)),
              speed:median(paired.map(r=>control.get(r[0])/r[2])),paired:paired.length};
    });
  }
  return {plan,one,median,evidence};
})();
