/* CiteWise experimental browser implementation. Source-grounded retrieval, no provider. */
function makeIndex(passages, stopWords){
 const stop=new Set(stopWords), docs=passages.map(p=>[p.title,p.title,p.location,p.text].join(' '));
 const word=s=>s.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)?.filter(t=>!stop.has(t))||[];
 const tokens=s=>{let a=word(s);return a.concat(a.slice(0,-1).map((t,i)=>t+' '+a[i+1]));};
 function chars(s){const result=[];for(const t of s.toLowerCase().trim().split(/\s+/)){if(!t)continue;let p=' '+t+' ';for(let n=3;n<=5;n++){let count=Math.max(1,p.length-n+1);for(let i=0;i<count;i++)result.push(p.slice(i,i+n));if(p.length<n)break;}}return result;}
 function vectorizer(analyzer){const counts=a=>{let m=new Map();for(const w of a)m.set(w,(m.get(w)||0)+1);return m;};
 const rows=docs.map(s=>counts(analyzer(s)));const df=new Map();rows.forEach(r=>r.forEach((v,k)=>df.set(k,(df.get(k)||0)+1)));
 const idf=new Map([...df].map(([k,d])=>[k,1+Math.log((1+rows.length)/(1+d))]));
 const normalize=r=>{let v=new Map(),sum=0;for(let [k,n] of r){if(!idf.has(k))continue;let value=(1+Math.log(n))*idf.get(k);v.set(k,value);sum+=value*value;}let norm=Math.sqrt(sum);if(norm)for(let [k,vv] of v)v.set(k,vv/norm);return v;};
 const vectors=rows.map(normalize);return q=>{const a=normalize(counts(analyzer(q)));return vectors.map(v=>{let s=0;for(const [k,x] of a)s+=x*(v.get(k)||0);return s;});};}
 const W=vectorizer(tokens),C=vectorizer(chars);
 return q=>{let w=W(q),c=C(q);let a=passages.map((p,i)=>({...p,score:.78*w[i]+.22*c[i]})).sort((x,y)=>y.score-x.score||x.id.localeCompare(y.id));let top=a[0]?.score||0;return a.slice(0,3).filter(x=>x.score>=.12&&x.score>=top*.52).map((p,i)=>({...p,label:i+1,score:Math.round(p.score*1000)/1000}));};
}
if(typeof module!=='undefined')module.exports={makeIndex};
