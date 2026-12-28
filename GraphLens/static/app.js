"use strict";
const $=id=>document.getElementById(id);
const make=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e};
async function request(url,opts){const res=await fetch(url,opts);if(!res.ok){const obj=await res.json().catch(()=>({}));throw Error(JSON.stringify(obj.detail||res.statusText))}return res.json()}
function options(el,values){for(const value of values){const o=make("option",value);o.value=value;el.append(o)}}
async function load(){try{const [opts,health,ev]=await Promise.all([request("/v1/options"),request("/v1/health"),request("/v1/evaluation")]);options($("user"),opts.users);options($("method"),opts.methods);$("method").value="hybrid";options($("level"),opts.levels);
for(const topic of opts.topics){const lb=make("label",undefined,"topic");const cb=make("input");cb.type="checkbox";cb.value=topic;lb.append(cb,document.createTextNode(topic));$("topics").append(lb)}
for(const [value,label] of [[health.catalog_size,"Fictional resources"],[health.learners,"Synthetic learners"],[health.train_events,"Train interactions"],[ev.test_events,"Holdout interactions"]]){const el=make("div",undefined,"stat");el.append(make("strong",value),make("small",label));$("stats").append(el)}
$("evalnote").textContent=ev.protocol
for(const [method,m] of Object.entries(ev.metrics)){const tr=make("tr",undefined,method==="hybrid"?"hybrid":"");tr.append(make("td",method));for(const key of ["precision","recall","ndcg","mrr","hit_rate","catalog_coverage"])tr.append(make("td",(m[key]*100).toFixed(1)+"%"));$("metrics").append(tr)}
const first=$("topics").querySelector("input");if(first)first.checked=true;await rank()
}catch(e){$("status").textContent="Unable to load: "+e.message}}
async function rank(){const btn=$("controls").querySelector("button");btn.disabled=true;$("status").textContent="Ranking…";try{
const user=$("user").value||null, topics=Array.from($("topics").querySelectorAll("input:checked")).map(e=>e.value),k=Number($("k").value)
const response=await request("/v1/recommend",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user,topics,k,method:$("method").value,level:$("level").value||null})})
$("mode").textContent=response.mode.replace("_"," ");const root=$("recommendations");root.replaceChildren()
response.recommendations.forEach((r,i)=>{const card=make("article",undefined,"rec"),body=make("div"),score=make("div",r.score.toFixed(3),"score");body.append(make("h3",r.title),make("div",r.topics.join(" · ")+" · "+r.level+" · "+r.duration+" min","meta"),make("p",r.reasons.join(" • "),"reason"));const bar=make("div",undefined,"bar"),inside=make("i");inside.style.width=(Math.max(0,Math.min(1,r.score))*100)+"%";bar.append(inside);score.append(bar);card.append(make("div",String(i+1).padStart(2,"0"),"rank"),body,score);root.append(card)})
if(response.recommendations.length===0)root.append(make("p","No eligible resources. Try a different level."))
$("history").replaceChildren()
if(user){const h=await request("/v1/users/"+encodeURIComponent(user)+"/history");$("history").append(make("strong","Excluded training history ("+h.items.length+")"),make("p",h.items.map(x=>x.id).join(", ")))}
$("status").textContent=response.recommendations.length+" eligible recommendations returned."
}catch(e){$("status").textContent="Unable to rank: "+e.message}finally{btn.disabled=false}}
$("controls").addEventListener("submit",e=>{e.preventDefault();rank()});load()
