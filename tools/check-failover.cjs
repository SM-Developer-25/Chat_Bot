const assert = require("node:assert/strict");
const source = require("node:fs").readFileSync(__dirname + "/../server.js","utf8");
const code = source.slice(source.indexOf("function withTimeout("),source.indexOf("async function timedChat("));
const sleep = ms => new Promise(resolve=>setTimeout(resolve,ms));
let primarySignal;
const other = async()=>{throw Error("unexpected backend")};
const config = {
  PROVIDER:"gemini", GEMINI_KEY:"mock", CLOUDFLARE_READY:true, GROQ_KEY:"",
  OPENCODE_KEY:"", OPENROUTER_KEY:"", NVIDIA_KEYS:[], POLLINATIONS_KEY:"",
  boundHistory:h=>h,historyHasImage:()=>false, providerCooldown:{},
  geminiTurn:async(h,o)=>{primarySignal=o.signal;await sleep(90);o.onDelta("late");return {text:"late"}},
  cloudflareTurn:async(h,o)=>{assert(primarySignal.aborted);assert(!o.model);o.onDelta("backup");return {text:"backup"}},
  groqTurn:other,nvidiaTurn:other,pollinationsTurn:other,openCodeTurn:other,openRouterTurn:other,
  badOutput:/never-match/,
};
const {modelTurn,attemptProvider}=new Function(...Object.keys(config),code+";return {modelTurn,attemptProvider}")(...Object.values(config));
(async()=>{
  const output=[];
  const opts={onDelta:t=>output.push(t),deadline:Date.now()+5000,model:"gemini-test"};
  const realTimer=global.setTimeout;
  // Run the first-byte deadline in accelerated time.
  global.setTimeout=(fn,ms,...args)=>realTimer(fn,ms>1500 && ms<3000?15:ms,...args);
  try {
    const reply=await modelTurn([],opts);
    assert.equal(reply.text,"backup");
    await sleep(120);
    assert.deepEqual(output,["backup"]);
  } finally {global.setTimeout=realTimer}
  const result=await attemptProvider(async(h,o)=>{
    o.onDelta("start");await sleep(55);o.onDelta("end");return {text:"startend"};
  },[],opts,"gemini",15,500);
  assert.equal(result.text,"startend");
  await assert.rejects(attemptProvider(async(h,o)=>{o.onDelta("start");return new Promise(()=>{})},[],opts,"gemini",10,35),{status:504});
  console.log("Passed stalled primary, backup, stale text, active stream and hard deadline");
})().catch(e=>{console.error(e);process.exitCode=1});
