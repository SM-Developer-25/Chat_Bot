const assert = require("node:assert/strict");
const fs = require("node:fs");
const {directoryAnswer, isTamilNaduCM, protectStream, badOutput} = require("../live-search");
const source = fs.readFileSync(__dirname + "/../server.js","utf8");
const extract = (a,b) => source.slice(source.indexOf(a),source.indexOf(b,source.indexOf(a)));
const strip = new Function(extract("function stripHtml", "async function searchImages")+";return stripHtml")();
const realtime = new Function("require",extract("const REALTIME_TOPIC_PATTERNS", "// Abbreviations used")+";return isRealtimeQuery")(()=>require("../live-search"));
(async()=>{
  for(const q of ["Tamil Nadu Chief Minister", "TN CM", "Who is the chief minister of Tamil Nadu?"]) {
    assert(isTamilNaduCM(q)); assert(realtime(q));
  }
  assert(!isTamilNaduCM("Tamil Nadu chief minister in 2004"));
  assert(realtime("hey latest cricket score"));
  assert(!realtime("hello"));
  const mock = async()=>new Response("<table><tr><td>Honorable Chief Minister</td><td>Thiru A. Example</td></tr></table>");
  assert.match(await directoryAnswer(mock,strip),/A. Example/);
  assert.equal(await directoryAnswer(async()=>new Response("Unavailable",{status:503}),strip),null);
  const leak = '<antml_tool_call name="search_web" arguments="{ "query": "Tamil Nadu Chief Minister" }">svgsvgsvgsvgsvgsvg';
  assert(badOutput.test(leak));
  assert(badOutput.test("svgsvgsvgsvgsvgsvg"));
  let out="";
  const guarded=protectStream({onDelta:s=>out+=s});
  for(const ch of leak) guarded.onDelta(ch);
  assert.equal(out,"");
  guarded.onReset(); guarded.onDelta("Hello");
  assert.equal(out,"Hello");
  console.log("Live routing, directory parsing, failure, tool leakage and reset checks passed");
})().catch(e=>{console.error(e);process.exitCode=1});

const {lookupCM, relevantOfficeResult} = require("../live-search");
(async()=>{
  const q="Who is the current Chief Minister of Tamil Nadu?";
  for (const title of ["Chief leadership network", "Chief AV mounts", "Chief dictionary definition", "Kansas City Chiefs", "Tamil Nadu football", "Chief Minister of Kerala", "Former Chief Minister of Tamil Nadu"]) {
    assert.equal(relevantOfficeResult({title},q), false,title);
  }
  assert.equal(relevantOfficeResult({title:"Tamil Nadu Chief Minister",snippet:"Official directory"},q),true);
  assert.equal(relevantOfficeResult({title:"Chief Minister of Goa"},"TN CM"),false);
  for(const question of [q,"who is tamilnadu cm now","Tamil Nadu's current chief minister","TN CM name","who is the CM of Tamil Nadu today?", "தமிழக முதல்வர் யார்?"]) assert(isTamilNaduCM(question),question);
  for(const question of ["Who was Tamil Nadu CM in 2012?", "Tamil Nadu deputy CM", "Tamil Nadu chief minister salary"]) assert(!isTamilNaduCM(question));
  const failed = async()=>new Response("offline",{status:503});
  const get = async url=>url.includes("neva.gov.in") ?
    new Response("<a href='/profile'><span>Hon&#39;ble Chief Minister</span><b>Thiru JOSEPH VIJAY C.</b></a>") : failed();
  assert.match(await lookupCM(get,strip),/JOSEPH VIJAY C\./);
  assert.match(await lookupCM(failed,strip,Date.parse("2026-12-25T12:00Z")),/couldn't refresh/);
  assert.equal(await lookupCM(failed,strip,Date.parse("2027-01-02T12:00Z")),null);
  const run = new Function("fetch","isTamilNaduCM","lookupCM","stripHtml",
    extract("async function runModelTurn","const upload = multer")+";return runModelTurn")(get,isTamilNaduCM,lookupCM,strip);
  const answer=await run({history:[{role:"user",parts:[{type:"text",text:q}]}]});
  assert.match(answer.reply,/tnla.neva.gov.in/);
  console.log("Office and location filtering, alternate source, expiry and direct chat route passed");
})().catch(e=>{console.error(e);process.exitCode=1});
