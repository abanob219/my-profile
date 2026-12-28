const $=id=>document.getElementById(id);
let collection="demo";
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
async function request(url,opts={}){const r=await fetch(url,opts);const data=await r.json();if(!r.ok)throw Error(typeof data.detail==="string"?data.detail:"Request could not be completed.");return data;}
async function stats(){try{const s=await request("/api/metrics");$("req").textContent=s.requests;$("lat").textContent=s.mean_latency_ms;}catch{}}
async function init(){try{const h=await request("/api/health");$("health").textContent="● Engine ready";if(h.optional_llm){$("llmWrap").hidden=false;}}catch{$("health").textContent="Engine unavailable";}await stats();}
function render(r){
 const box=$("result");box.replaceChildren();const wrap=el("div",undefined,"answer");
 wrap.append(el("div",r.mode.replaceAll("_"," ").toUpperCase()+" · "+r.latency_ms+" ms","meta"),el("h2",r.mode==="abstain"?"Not enough evidence":"Answer"),el("div",r.answer,"text"));
 if(r.citations.length){wrap.append(el("h3","Supporting sources"));for(const c of r.citations){const card=el("article",undefined,"citation");card.append(el("b","["+c.label+"] "+c.title),el("small",c.location+" · relevance "+Math.round(c.score*100)+"%"),el("p",c.text));if(c.url){const link=el("a","Open primary source ↗");link.href=c.url;link.target="_blank";link.rel="noopener noreferrer";card.append(link);}wrap.append(card);}}
 box.append(wrap);
}
$("form").addEventListener("submit",async e=>{e.preventDefault();const q=$("q").value.trim();if(q.length<3)return;$("error").textContent="";$("ask").disabled=true;$("ask").textContent="Searching…";try{render(await request("/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q,collection,generate:$("llm").checked})}));await stats();}catch(e){$("error").textContent=e.message;}finally{$("ask").disabled=false;$("ask").textContent="Find answer ↗";}});
for(const button of $("examples").querySelectorAll("button"))button.onclick=()=>{$("q").value=button.textContent;$("form").requestSubmit();};
$("file").onchange=async()=>{const f=$("file").files[0];if(!f)return;$("error").textContent="";try{const fd=new FormData();fd.append("file",f);const r=await request("/api/upload",{method:"POST",body:fd});if(collection!=="demo")await request("/api/collections/"+collection,{method:"DELETE"}).catch(()=>{});collection=r.collection;$("collectionName").textContent=r.name;$("collectionInfo").textContent=r.passages+" indexed passages";$("reset").hidden=false;$("examples").hidden=true;$("result").replaceChildren(el("p","Document indexed. Ask a question about it.","note"));}catch(e){$("error").textContent=e.message;}finally{$("file").value="";}};
$("reset").onclick=async()=>{try{await request("/api/collections/"+collection,{method:"DELETE"});}catch{}collection="demo";$("collectionName").textContent="NYC driver guidance";$("collectionInfo").textContent="Curated public-source summaries";$("reset").hidden=true;$("examples").hidden=false;$("result").replaceChildren(el("p","Demo collection restored.","note"));};
init();
