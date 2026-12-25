// Run with node tools/check-stream.cjs. No API key or external calls.
const fs = require('node:fs'), assert = require('node:assert/strict');
const source = fs.readFileSync(__dirname+'/../server.js','utf8');
const html = fs.readFileSync(__dirname+'/../public/index.html','utf8');
for (const match of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/gi)) new Function(match[1]);
const models = {};
const turn = new Function('ai','TEXT_MODEL','historyToGemini','currentSystemInstruction','GEMINI_TOOLS','tempFor',
 source.slice(source.indexOf('async function geminiTurn'),source.indexOf('async function groqTurn'))+';return geminiTurn')({models},'gemini-test',()=>[],()=>'',[],()=>0.7);
(async()=>{
 const events=[];
 const opts={onDelta:x=>events.push(x),onReset:()=>events.push('RESET')};
 models.generateContentStream=async function*(){
   yield {text:'Hello'};
   assert.deepEqual(events,['Hello']);
   yield {text:' world',usageMetadata:{promptTokenCount:3,candidatesTokenCount:2},candidates:[{finishReason:'STOP'}]};
 };
 const result=await turn([],opts);
 assert.equal(result.text,'Hello world');
 assert.equal(result.usage.output,2);
 assert.equal(result.finishReason,'stop');
 models.generateContentStream=async function*(){
   yield {text:'draft'};
   yield {functionCalls:[{name:'search',id:'1'}]};
 };
 assert.equal((await turn([],opts)).toolCalls[0].name,'search');
 assert.equal(events.at(-1),'RESET');
 models.generateContent=async()=>({text:'complete'});
 assert.equal((await turn([])).text,'complete');
 models.generateContentStream=async function*(){yield {text:'partial'};throw Error('disconnect')};
 await assert.rejects(turn([],opts),/disconnect/);
 assert.equal(events.at(-1),'RESET');
 console.log('Passed inline JS syntax, incremental delivery, usage, tools, non-streaming and interruption checks');
})().catch(e=>{console.error(e);process.exitCode=1});
