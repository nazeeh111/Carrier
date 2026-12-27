(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const fmt = (x,digits=1) => x==null ? "—" : x.toLocaleString("en-US",{
    minimumFractionDigits:digits,maximumFractionDigits:digits
  });
  const ratio = x=>x==null?"—":fmt(x,x<.01?4:3)+"×";
  const methods = {
    single:"One GPU · sign",serial:"Serial shards",adamw:"One GPU · AdamW",dense:"Dense FP32",
    dense_scheduled:"Dense · scheduled",owner:"Balanced owner",deflate:"DEFLATE",
    exponents:"Exponent window",vote:"One-bit vote",ef:"Error feedback",stream:"Streaming DiLoCo",
    carrier:"Carrier · time",carrier_cost:"Carrier · cost",carrier_fused:"Carrier · one bucket",
    "tree-1-1-1-1-1-1":"Six one-bit rounds"
  };
  const fields=["gbps","latency_us","second_hour","egress_gb"];
  const showError = msg => { $("notice").textContent=msg; $("notice").hidden=!msg; };
  if (!globalThis.study || !globalThis.CarrierPlanner) {
    showError("Study data unavailable. Open the complete release or keep the lab files together.");
    return;
  }
  const {plan,evidence}=CarrierPlanner;
  const profile = () => study.links[Number($("profile").value)];
  const link = () => Object.assign({},profile(),Object.fromEntries(fields.map(f=>[f,$(f).valueAsNumber])));
  const text = (x,y,s,anchor="start") =>
    '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+s+"</text>";
  const line = (x,y,x2,y2,color,more="") =>
    '<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" '+more+'/>';
  function svg(w,h,title,inner) {
    return '<svg role="img" aria-label="'+title+'" viewBox="0 0 '+w+" "+h+'">'+inner+'</svg>';
  }
  const box = (x,y,w,h,fill) => '<rect x="'+x+'" y="'+y+'" width="'+w+
    '" height="'+h+'" rx="2" fill="'+fill+'"/>';
  const place = (x,l,r) => l+(Math.log10(x)+2)*(r-l)/5;
  const cache = new Map();
  function samples(l,obj,base) {
    const key=[obj,base,l.latency_us,l.second_hour,l.egress_gb].join("/");
    if(cache.has(key)) return cache.get(key);
    const data=Array.from({length:101},(_,i)=>{
      const gbps=10**(i/20-2), cfg={...l,gbps};
      return [gbps,plan(cfg,obj,base).speed,plan(cfg,"time",base,true).speed];
    });
    if(cache.size>24) cache.clear();
    cache.set(key,data);
    return data;
  }
  function drawCurve(l,obj,base,pick) {
    const w=Math.max(220,$("curve").clientWidth), h=220;
    const L=40,R=w-10,B=h-26;
    const data=samples(l,obj,base);
    const top=Math.max(1.25,Math.ceil(4*Math.max(...data.flatMap(x=>x.slice(1)))+.01)/4);
    const y=v=>B-v/top*(B-16);
    const path=i=>'<polyline points="'+data.map(r=>place(r[0],L,R)+","+y(r[i])).join(" ")+
      '" fill="none" stroke="'+(i===1?"var(--accent)":"var(--compare)")+'" stroke-width="'+
      (i===1?2.5:1.5)+'"/>';
    let image="";
    for (let i=0;i<=5;i++) {
      const tick=i*top/5, pos=y(tick);
      image+=line(L,pos,R,pos,"#323238")+text(L-8,pos+4,fmt(tick,2),"end");
    }
    for(let i=-2;i<=3;i++) {
      const x=place(10**i,L,R);
      image+=text(x,h-4,(i===3?"1k":10**i),i===3?"end":i===-2?"start":"middle");
    }
    const px=place(l.gbps,L,R);
    image+=line(L,y(1),R,y(1),"#9b9ca5",'stroke-dasharray="4 4"')+path(2)+path(1);
    image+=line(px,12,px,B,"#66dbbe");
    image+='<circle r="4" fill="var(--accent)" stroke="var(--panel)" stroke-width="2" cx="'+px+
      '" cy="'+y(pick.speed)+'"/>';
    $("curve").innerHTML=svg(w,h,"Predicted speedup against the selected one-device baseline by Gbit per second",image);
    const faster=data.filter(row=>row[1]>1);
    const cross=faster.length?("First faster sample at "+fmt(faster[0][0],2)+" Gbit/s."):
      "No sampled bandwidth beats this baseline.";
    $("cross").textContent=cross+" Sweep from 0.01 to 1,000 Gbit/s at "+fmt(l.latency_us,1)+" µs one way.";
  }
  function drawSchedule(pick) {
    const w=Math.max(220,$("timeline").clientWidth), h=96;
    const L=76,R=w-8;
    const x=v=>L+(R-L)*v/pick.end;
    const bw=v=>(R-L)*v/pick.end;
    const ticks=w>550?5:2;
    let image=text(0,18,"Compute")+text(0,50,"Duplex");
    for(let i=0;i<=ticks;i++) {
      const t=pick.end*i/ticks;
      image+=line(x(t),0,x(t),60,"#34343b")+
        text(x(t),82,fmt(t/1000,pick.end<8000?2:1)+(i===ticks?" ms":""),i===ticks?"end":i===0?"start":"middle");
    }
    image+=box(L,5,bw(study.model.half),16,"#858691");
    const layer=["Output","Block 2","Block 1","Input"];
    const describe=b=>b.h-b.l===1?layer[b.l]:layer[b.l]+" → "+layer[b.h-1];
    let rows="";
    for (const [i,b] of pick.stages.entries()) {
      const title=describe(b), name=b.method.startsWith("tree")?
        "Digits "+b.method.slice(5).split("-").join(" · "):methods[b.method];
      image+=line(x(b.ready),21,x(b.ready),38,"#66dbbe");
      image+='<g><title>'+title+" / "+name+" / "+fmt(b.duration)+" µs</title>"+
        box(x(b.start),37,Math.max(.5,bw(b.duration)),16,i%2?"#a7c6be":"#57b49f")+"</g>";
      rows+="<tr><td>"+title+"</td><td>"+name+"</td><td>"+fmt(b.n,0)+
        "</td><td>"+fmt(b.ready,0)+" µs</td><td>"+fmt(b.rounds,Number.isInteger(b.rounds)?0:2)+
        "</td><td>"+fmt(b.bytes/1000)+" kB</td></tr>";
    }
    $("timeline").innerHTML=svg(w,h,"Compute and ordered transfers on a single duplex lane",image);
    $("buckets").innerHTML=rows;
    $("traffic").textContent=fmt(pick.end/1000,3)+" ms per step · "+fmt(pick.bytes*8/study.n,2)+" bits per coordinate";
  }
  function replay() {
    const l=profile();
    const target=$("target").value;
    const entries=evidence(l.name,target,$("ref").value);
    const altered=fields.some(f=>l[f]!==$(f).valueAsNumber);
    $("replay-note").textContent=entries.length?
      "Frozen "+l.name+" profile · "+l.gbps+" Gbit/s, "+l.latency_us+" µs, $"+fmt(l.second_hour,2)+
      "/hour second GPU, $"+fmt(l.egress_gb,3)+"/GB. "+
      (altered?"Custom settings only change the forecast. ":"")+
      "Medians over hits by step "+study.cap+". Speedup uses paired hits against "+$("ref").selectedOptions[0].textContent+".":
      "No replay records in this build.";
    $("results").innerHTML=entries.sort((a,b)=>b.hits-a.hits || a.ms-b.ms).map(row=>
      "<tr><td>"+methods[row.name]+"</td><td>"+fmt(row.steps,0)+"</td><td>"+
      (row.ms==null?"—":fmt(row.ms)+" ms")+"</td><td>"+
      (row.cost==null?"—":fmt(row.cost)+" µUSD")+"</td><td>"+ratio(row.speed)+
      "</td><td>"+row.hits+" / "+row.total+"</td></tr>").join("");
  }
  function draw() {
    const bad=fields.find(f=>!$(f).validity.valid);
    $("packets").hidden=!!bad;
    document.querySelector(".main-panel").hidden=!!bad;
    showError(bad?"Enter a value between "+$(bad).min+" and "+$(bad).max+" for "+$(bad).parentNode.firstChild.textContent.trim().toLowerCase()+".":"");
    replay();
    if (bad) return;
    const l=link(),obj=$("objective").value,base=$("ref").value;
    const pick=plan(l,obj,base);
    const metrics=[["Speedup",ratio(pick.speed)],["Cost ratio",ratio(pick.ratio)],
      ["Two GPUs",fmt(pick.us/1000)+" ms"],["One GPU",fmt(pick.ref/1000)+" ms"]];
    $("metrics").innerHTML=metrics.map(([k,v])=>"<div><dt>"+k+"</dt><dd>"+v+"</dd></div>").join("");
    $("call").textContent=(pick.speed>1?"Faster":"No time saving")+" · "+
      (pick.ratio<1?"Lower bill":"No cost saving");
    drawCurve(l,obj,base,pick);
    drawSchedule(pick);
  }
  function reset() {
    for(const f of fields) $(f).value=profile()[f];
    draw();
  }
  $("profile").replaceChildren(...study.links.map((l,i)=>new Option(l.name,i)));
  $("profile").value=String(study.links.findIndex(x=>x.name==="campus5"));
  $("profile").addEventListener("change",reset);
  $("reset").addEventListener("click",reset);
  $("controls").addEventListener("submit",e=>e.preventDefault());
  for(const f of fields) $(f).addEventListener("input",draw);
  for(const id of ["ref","objective","target"]) $(id).addEventListener("change",draw);
  function setRate(e) {
    const rect=$("curve").getBoundingClientRect();
    const pos=Math.max(0,Math.min(1,(e.clientX-rect.left-40)/(rect.width-50)));
    $("gbps").value=Number((10**(pos*5-2)).toPrecision(4));
    draw();
  }
  $("curve").addEventListener("pointerdown",e=>{
    if(e.button!==0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setRate(e);
  });
  $("curve").addEventListener("pointermove",e=>{
    if(e.buttons===1 && e.currentTarget.hasPointerCapture(e.pointerId)) setRate(e);
  });
  const links=[...document.querySelectorAll("nav a:not(.brand)")];
  const mark=()=>{
    let active=links[0];
    for(const a of links) if(document.querySelector(a.hash).getBoundingClientRect().top<innerHeight*.45) active=a;
    if(innerHeight+scrollY>=document.documentElement.scrollHeight-1) active=links.at(-1);
    links.forEach(a=>a===active?a.setAttribute("aria-current","location"):a.removeAttribute("aria-current"));
  };
  window.addEventListener("scroll",mark,{passive:true});
  let lastWidth=innerWidth;
  window.addEventListener("resize",()=>{if(innerWidth!==lastWidth){lastWidth=innerWidth;draw();}});
  reset();
  mark();
})();
