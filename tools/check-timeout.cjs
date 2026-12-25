const assert = require('node:assert/strict');
const {EventEmitter} = require('node:events');
const source = require('node:fs').readFileSync(__dirname+'/../server.js','utf8');
function section(a,b){
  const i=source.indexOf(a), j=source.indexOf(b,i);
  assert(i>=0 && j>i);
  return source.slice(i,j);
}
const helpers = section('function withTimeout(', 'async function modelTurn(')
  +section('async function timedChat(', 'async function runModelTurn(');
const route = section('function requestedFile(', '// Export a completed answer') + section('app.post("/api/chat"', '\n});')+'\n});';
const sessions=new Map();
let handler, calls=0;
const mocks = {
  app:{post:(_,__,h)=>handler=h},upload:{single:()=>{}}, API_KEY:'mock',
  requireAuth:()=>({id:'user'}), sessions, deriveTitle:x=>x, saveSessions:()=>{},
  runModelTurn:async()=>{calls++;return {reply:'Provider response'}},
};
const timedChat=new Function(...Object.keys(mocks),helpers+route+';return timedChat;')(...Object.values(mocks));
async function send(message,stream){
  const res=new EventEmitter(), frames=[];
  Object.assign(res,{setHeader(){},flushHeaders(){this.headersSent=true},
    write(s){frames.push(s)},end(){this.writableEnded=true},json(obj){this.body=obj}});
  await handler({body:{message,stream,sessionId:'chat123'}},res);
  if(stream==='1'){
    assert.match(frames[0],/^: connected/);
    assert(res.writableEnded);
    const done=JSON.parse(frames.at(-1).slice(6));
    assert.equal(done.type,'done');
    return done.message.text;
  }
  return res.body.message.text;
}
(async()=>{
  assert.match(await send('hi chatr','1'),/Hi!/);
  assert.match(await send('Hello!','0'),/Hi!/);
  assert.equal(calls,0);
  assert.equal(await send('Hi, explain gravity','1'),'Provider response');
  assert.equal(calls,1);
  assert.equal(sessions.get('chat123').messages.length,6);
  const session={history:[{role:'user',parts:[{type:'text',text:'Explain gravity'}]}]};
  let release;
  await assert.rejects(timedChat(session,{},draft=>new Promise(resolve=>{
    release=()=>{draft.history.push({role:'model'});resolve({reply:'Late'});};
  }),20), {status:504});
  release();
  await new Promise(r=>setImmediate(r));
  assert.equal(session.history.length,1);
  console.log('Chat handler passed: streamed and JSON greetings, provider routing, deadline and late history isolation');
})().catch(e=>{console.error(e);process.exitCode=1});
