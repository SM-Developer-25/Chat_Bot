const fs=require("node:fs"),assert=require("node:assert/strict");
const source=fs.readFileSync(__dirname+"/../server.js","utf8");
const code=source.slice(source.indexOf("function requestedFile("),source.indexOf('app.post("/api/chat"'));
let handler;
const requested=new Function("app","requireAuth","require",code+";return requestedFile")(
 {post:(path,cb)=>handler=cb},r=>r.allowed,require("node:module").createRequire(__dirname+"/../server.js"));
assert.equal(requested("Make a PPT on planets"),"pptx");
assert.equal(requested("Create a Word document"),"docx");
assert.equal(requested("Give me a PDF"),"pdf");
assert.equal(requested("Explain PowerPoint"),"");
async function check(format,allowed=true){
 const result={setHeader(){},send(b){this.bytes=b},status(s){this.code=s;return this},json(){}};
 await handler({allowed,body:{format,title:"Title & text",content:"## Intro\nA < B\n## Next\nதமிழ்"}},result);
 return result;
}
(async()=>{
 for(const ext of ["pptx","docx"]){
  const {bytes}=await check(ext);
  assert.equal(bytes.readUInt32LE(),0x04034b50);
  assert.equal(bytes.readUInt32LE(bytes.length-22),0x06054b50);
 }
 for(const ext of ["txt","md"])assert.match((await check(ext)).bytes.toString(),/தமிழ்/);
 assert.equal((await check("exe")).code,400);
 assert.equal((await check("docx",false)).bytes,undefined);
 console.log("Export access, format detection, Office, Markdown, text and invalid format checks passed");
})().catch(e=>{console.error(e);process.exitCode=1});
