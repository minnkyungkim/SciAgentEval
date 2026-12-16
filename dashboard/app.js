// Data are restricted to public derived fields; no raw scientific claims or input packets.
"use strict";
const data = JSON.parse(document.getElementById("payload").textContent);
const $ = id => document.getElementById(id);
const model = key => ({qwen:"Qwen",smol:"SmolLM2",T:"Tie",U:"Unjudgeable",invalid:"Invalid"})[key] || key;
const relation = key => ({S:"Support",C:"Contradict",U:"Insufficient",invalid:"Invalid"})[key] || "—";
function cell(text) { const td=document.createElement("td"); td.textContent=text??"—"; return td; }
function tag(text,key) { const td=cell(""); const span=document.createElement("span"); span.className="tag "+key; span.textContent=text; td.append(span); return td; }
function pmid(id) { const td=cell(""); const a=document.createElement("a"); a.href="https://pubmed.ncbi.nlm.nih.gov/"+encodeURIComponent(id)+"/"; a.target="_blank"; a.rel="noopener noreferrer"; a.textContent=id; td.append(a); return td; }
function row(...cells) { const tr=document.createElement("tr");tr.append(...cells);return tr; }
function matches(id, val){return !$(id).value||$(id).value===String(val);}
function search(id, val){return String(val).toLowerCase().includes($(id).value.trim().toLowerCase());}
function paginator({items, filters, accepts, rows, counter, prev, next}) {
  let page=0;const limit=12;
  function render(){
    const list=items.filter(accepts),pages=Math.max(1,Math.ceil(list.length/limit));
    page=Math.max(0,Math.min(page,pages-1));const target=$(rows);target.replaceChildren();
    for(const rec of list.slice(page*limit,(page+1)*limit))target.append(rec.render());
    $(counter).textContent=list.length?("Showing "+(page*limit+1)+"–"+Math.min((page+1)*limit,list.length)+" of "+list.length):"No matching records";
    $(prev).disabled=page===0;$(next).disabled=page>=pages-1;
  }
  for(const id of filters){ const el=$(id);el.addEventListener(id.toLowerCase().includes("search")?"input":"change",()=>{page=0;render();});}
  $(prev).addEventListener("click",()=>{page--;render()});$(next).addEventListener("click",()=>{page++;render()});render();
}
paginator({items:data.cases.map(x=>({...x,render:()=>row(pmid(x.pmid),cell(x.gold),cell(x.v1_answer),cell(x.v2_answer),tag(x.change.replaceAll("_"," "),x.change))})),filters:["change","label","search"],accepts:x=>matches("change",x.change)&&matches("label",x.gold)&&search("search",x.pmid),rows:"caseRows",counter:"caseCount",prev:"prev",next:"next"});
function renderLegacy(){
  $("judgeRows").replaceChildren();
  for(const x of data.legacy.filter(x=>matches("judgeFilter",x.correct?"correct":"incorrect"))){
    const c=pmid(x.pmid);c.prepend(document.createTextNode(x.pair_id+" / "));
    $("judgeRows").append(row(c,tag(x.choice,x.correct?"correct":"incorrect"),cell(x.correct_choice),cell(x.confidence),cell(x.evidence_index),cell(x.reason)));
  }
}
$("judgeFilter").addEventListener("change",renderLegacy);renderLegacy();
paginator({items:data.generations.map(x=>({...x,render:()=>row(pmid(x.pmid),cell(model(x.model)),cell(x.gold),cell(x.answer),tag(x.parse_valid?"Yes":"No",x.parse_valid?"valid":"invalid"),tag(x.citation_valid?"Yes":"No",x.citation_valid?"valid":"invalid"),tag(x.answer===x.gold?"Exact match":"Wrong / invalid",x.answer===x.gold?"correct":"incorrect"))})),filters:["genModel","genCorrect","genCitation","genSearch"],accepts:x=>matches("genModel",x.model)&&matches("genCorrect",x.answer===x.gold?"correct":"incorrect")&&matches("genCitation",x.citation_valid?"valid":"invalid")&&search("genSearch",x.pmid),rows:"genRows",counter:"genCount",prev:"genPrev",next:"genNext"});
paginator({items:data.pairs.map(x=>({...x,render:()=>row(pmid(x.pmid),cell(model(x.judge)),cell(model(x.candidate_A)),cell(model(x.candidate_B)),cell(String(x.rep+1)+" / "+x.seed),tag(x.choice,x.choice==="U"?"unknown":""),cell(model(x.identity)))})),filters:["pairModel","pairChoice","pairOrder","pairSearch"],accepts:x=>matches("pairModel",x.judge)&&matches("pairChoice",x.choice)&&matches("pairOrder",x.order)&&search("pairSearch",x.pmid),rows:"pairRows",counter:"pairCount",prev:"pairPrev",next:"pairNext"});
paginator({items:data.nli.map(x=>({...x,render:()=>row(x.source==="generated"?pmid(x.pmid):cell("SciFact "+x.claim_id),cell(x.gold?relation(x.gold):"Not labeled"),tag(relation(x.prediction),x.prediction),x.gold?tag(x.gold===x.prediction?"Match":"Mismatch",x.gold===x.prediction?"correct":"incorrect"):cell("Not scored"),cell(x.tokens+" / "+x.tokens_before),tag(x.truncated?"Yes":"No",x.truncated?"invalid":"valid"))})),filters:["nliSource","nliPrediction","nliTruncation","nliSearch"],accepts:x=>matches("nliSource",x.source)&&matches("nliPrediction",x.prediction)&&matches("nliTruncation",x.truncated?"yes":"no")&&search("nliSearch",x.source==="generated"?x.pmid:x.claim_id),rows:"nliRows",counter:"nliCount",prev:"nliPrev",next:"nliNext"});
