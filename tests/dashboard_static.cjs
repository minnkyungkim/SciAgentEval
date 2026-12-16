// SciAgentEval | Project owner and maintainer: Minnkyung Kim. See NOTICE.md.
// Execute the generated script against a small simulated DOM. Browser layout is tested separately.
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync("SciAgentEval_Dashboard.html","utf8");
assert.strictEqual(html,fs.readFileSync("docs/index.html","utf8"));
const payload=html.match(/<script type="application\/json" id="payload">([\s\S]*?)<\/script>/)[1];
const js=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const data=JSON.parse(payload);
assert.deepStrictEqual([data.cases.length,data.legacy.length,data.generations.length,data.pairs.length,data.nli.length],[500,24,48,192,48]);
class El {constructor(tag=""){this.tag=tag;this.children=[];this.textContent="";this.value="";this.events={};this.disabled=false;}append(...x){this.children.push(...x)}prepend(...x){this.children.unshift(...x)}replaceChildren(){this.children=[]}addEventListener(e,cb){this.events[e]=cb}}
const keys=["payload","change","label","search","prev","next","caseRows","caseCount","judgeFilter","judgeRows","genModel","genCorrect","genCitation","genSearch","genRows","genCount","genPrev","genNext","pairModel","pairChoice","pairOrder","pairSearch","pairRows","pairCount","pairPrev","pairNext","nliSource","nliPrediction","nliTruncation","nliSearch","nliRows","nliCount","nliPrev","nliNext"];
const ids=Object.fromEntries(keys.map(k=>[k,new El(k)]));ids.payload.textContent=payload;
vm.runInNewContext(js,{document:{getElementById:x=>ids[x],createElement:x=>new El(x),createTextNode:x=>x}});
function set(id,v,type="change"){ids[id].value=v;ids[id].events[type]()}
function count(id,n){assert(ids[id].textContent.endsWith("of "+n),ids[id].textContent)}
assert.equal(ids.caseRows.children.length,12);count("caseCount",500);
const first=ids.caseRows.children[0].children[0].children[0].textContent;ids.next.events.click();assert.notEqual(ids.caseRows.children[0].children[0].children[0].textContent,first);
set("change","regressed");count("caseCount",51);set("search",ids.caseRows.children[0].children[0].children[0].textContent,"input");assert.equal(ids.caseRows.children.length,1);
set("judgeFilter","incorrect");assert.equal(ids.judgeRows.children.length,4);
count("genCount",48);set("genModel","qwen");count("genCount",24);set("genCitation","valid");assert.equal(ids.genRows.children.length,0);assert.equal(ids.genCount.textContent,"No matching records");set("genCitation","invalid");count("genCount",24);set("genCorrect","correct");count("genCount",8);
count("pairCount",192);set("pairModel","qwen");count("pairCount",96);set("pairChoice","U");count("pairCount",64);set("pairOrder","qwen_smol");count("pairCount",data.pairs.filter(x=>x.judge==="qwen"&&x.choice==="U"&&x.order==="qwen_smol").length);
count("nliCount",48);set("nliSource","generated");count("nliCount",24);set("nliPrediction","C");count("nliCount",6);set("nliTruncation","yes");assert(!ids.nliRows.children.length);set("nliTruncation","");set("nliSource","scifact");set("nliPrediction","");set("nliTruncation","yes");count("nliCount",6);
console.log("PASS: byte-identical HTML, all five explorers, filtering, paging, and empty states executed against simulated DOM.");
