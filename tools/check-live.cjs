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
