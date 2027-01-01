const $=id=>document.getElementById(id);
const make=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;};
let requestId=0;
async function json(url){const res=await fetch(url);const body=await res.json();if(!res.ok)throw new Error(typeof body.detail==="string"?body.detail:"Request failed");return body;}
async function init(){
 try{const h=await json("/api/health");$("health").textContent=h.ready?h.documents.toLocaleString()+" indexed functions":"Model not ready";}
 catch(e){$("health").textContent="API unavailable";}
 try{const m=await json("/api/metrics");const root=$("metrics");root.replaceChildren();
 for(const [name,stats] of Object.entries(m.test)){const item=make("div",undefined,"metric");const label=make("div",undefined,"metric-label");label.append(make("span",name.toUpperCase()+" MRR"),make("strong",stats.mrr.toFixed(3)));const bar=make("div",undefined,"bar");const inner=make("div");inner.style.width=(stats.mrr*100)+"%";bar.append(inner);item.append(label,bar,make("div","Recall@10: "+(stats["recall@10"]*100).toFixed(1)+"%","meta"));root.append(item);}
 root.append(make("p",m.candidate_count+" held-out candidates · epoch "+m.selected_epoch,"meta"));
 }catch(e){$("metrics").textContent=e.message;}
}
async function search(){
 const query=$("q").value.trim();if(query.length<2)return;
 const id=++requestId,mode=document.querySelector("input[name=mode]:checked").value;
 $("status").textContent="Searching…";$("results").replaceChildren();$("count").textContent="";
 try{const data=await json("/api/search?"+new URLSearchParams({q:query,mode,k:"8"}));if(id!==requestId)return;
 $("status").textContent=data.results.length?"":"No results";$("count").textContent=data.results.length+" matches";
 data.results.forEach((r,i)=>{const card=make("article",undefined,"result");card.append(make("h3",(i+1)+". "+r.symbol),make("div",r.module+" · source line "+r.line+" · "+r.split,"meta"),make("p",r.query),make("div","Lexical "+r.lexical_score.toFixed(3)+" · Neural "+r.neural_score.toFixed(3),"meta"));const pre=make("pre");pre.append(make("code",r.code));card.append(pre);$("results").append(card);});
 }catch(e){if(id===requestId)$("status").textContent=e.message;}
}
$("search").addEventListener("submit",e=>{e.preventDefault();search();});
$("examples").addEventListener("click",e=>{if(e.target.tagName==="BUTTON"){$("q").value=e.target.textContent;search();}});
init();
