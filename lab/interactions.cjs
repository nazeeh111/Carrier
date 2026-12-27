/* Headless unit checks on the controls with an in-memory event adapter.
   No browser, network, CSS layout or DOM rendering is involved. */
const assert=require("node:assert/strict"), fs=require("node:fs");
const html=fs.readFileSync(__dirname+"/index.html","utf8");
const elements={};
class Field{
  constructor(id){
    this.id=id;
    this.listeners={};
    this.clientWidth=920;
    this.validity={valid:true};
    this.parentNode={firstChild:{textContent:id}};
  }
  set value(x){this.current=String(x);}
  get value(){return this.current;}
  get valueAsNumber(){return Number(this.value);}
  get selectedOptions(){return [{textContent:this.value}];}
  addEventListener(name,handler){this.listeners[name]=handler;}
  dispatch(name,event={}){this.listeners[name]({currentTarget:this,...event});}
  replaceChildren(...options){this.options=options;}
  setPointerCapture(){}
  getBoundingClientRect(){return {width:this.clientWidth,left:0,top:900};}
}
for(const match of html.matchAll(/id="([^"]+)"/g)){
  assert.ok(!elements[match[1]]);
  elements[match[1]]=new Field(match[1]);
}
const main=new Field("main-panel");
global.document={
  getElementById:id=>elements[id],
  querySelector:q=>q===".main-panel"?main:elements[q.slice(1)],
  documentElement:{scrollHeight:1600},
  querySelectorAll:()=>[]
};
global.window=new Field("window");
global.innerWidth=1440;
global.innerHeight=900;
global.scrollY=0;
global.Option=class {constructor(label,value){Object.assign(this,{label,value});}};
Object.assign(elements.ref,{value:"single"});
Object.assign(elements.target,{value:"2.85"});
Object.assign(elements.objective,{value:"time"});
require("./data.js");
require("./planner.js");
require("./app.js");
const e=elements;
for(const [i,item] of study.links.entries()){
  e.profile.value=i; e.profile.dispatch("change");
  assert.equal(e.gbps.valueAsNumber,item.gbps);
  assert.ok(e["replay-note"].textContent.includes(item.name));
  assert.equal((e.results.innerHTML.match(/<tr>/g)||[]).length,15);
  assert.ok(e.metrics.innerHTML.includes(CarrierPlanner.plan(item).speed.toFixed(3)+"×"));
  assert.ok(e.buckets.innerHTML.includes("µs"));
}
for(const width of [390,768,1440]){
  global.innerWidth=width;
  e.timeline.clientWidth=e.curve.clientWidth=width-80;
  window.dispatch("resize");
  assert.ok(e.curve.innerHTML.includes('viewBox="0 0 '+(width-80)));
  for (const key of ["timeline","curve","results","metrics","buckets"]){
    assert.doesNotMatch(e[key].innerHTML,/NaN|undefined|Infinity/);
  }
}
e.curve.dispatch("pointerdown",{button:0,pointerId:10,clientX:40});
assert.equal(e.gbps.valueAsNumber,.01);
assert.ok(e["replay-note"].textContent.includes("Custom settings"));
e.reset.dispatch("click");
assert.equal(e.gbps.valueAsNumber,study.links.at(-1).gbps);
e.gbps.validity.valid=false;
e.gbps.dispatch("input");
assert.equal(e.notice.hidden,false);
e.gbps.validity.valid=true;
e.gbps.dispatch("input");
assert.equal(e.notice.hidden,true);
e.ref.value="adamw";e.ref.dispatch("change");
e.objective.value="money";e.objective.dispatch("change");
e.target.value="2.65";e.target.dispatch("change");
assert.ok(e.results.innerHTML.includes("1 / 3"));
console.log("Passed control, reset, missing hit, invalid field and SVG number checks");
