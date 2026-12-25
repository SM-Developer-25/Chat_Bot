const fs=require("node:fs"),assert=require("node:assert/strict");
const {EventEmitter}=require("node:events");
const source=fs.readFileSync(__dirname+"/../server.js","utf8");
function section(a,b){
  const i=source.indexOf(a), j=source.indexOf(b,i);
  assert(i>=0 && j>i);
  return source.slice(i,j);
}
async function test(PDFDocument){
  const code=section('function writeRichText(', 'function createPdf(')
    +section('function requestedFile(', '// Export a completed answer')
    +section('app.post("/api/chat"', '\n});')+'\n});';
  let handler,calls=0;
  const sessions=new Map();
  const mocks={PDFDocument, app:{post:(_,__,fn)=>handler=fn},upload:{single:()=>{}},API_KEY:'mock',
    requireAuth:()=>({id:'user'}),sessions,deriveTitle:s=>s,saveSessions(){},
    timedChat:async draft=>{
      calls++;
      assert.match(draft.history.at(-1).parts[0].text,/complete document body/);
      return {reply:'# Python Study Plan\n\n## Day one\n- Learn variables and loops.\n- Practice with **lists**.'};
    }};
  const refuse=new Function(...Object.keys(mocks),code+';return pdfRefusal;')(...Object.values(mocks));
  assert(refuse("I'm not capable of directly creating a PDF file in this chat."));
  async function send(message){
    const frames=[], res=new EventEmitter();
    Object.assign(res,{setHeader(){},flushHeaders(){this.headersSent=true},write:s=>frames.push(s),end(){}});
    await handler({body:{message,stream:'1',sessionId:'pdf-test'}},res);
    return JSON.parse(frames.at(-1).slice(6)).message;
  }
  assert((await send('make a PDF')).needsContent);
  const pasted=await send('Create PDF: My notes on gravity');
  assert.equal(pasted.documentText,'My notes on gravity');
  assert(pasted.pdfBytes);
  const drafted=await send('Create a PDF about Python');
  assert(drafted.pdfBytes);
  const previous=await send('Save this as PDF');
  assert.equal(previous.documentText,drafted.text);
  assert.equal(calls,1);
  assert(!sessions.get('pdf-test').messages.some(m=>m.pdfBytes));
  const pdf=Buffer.from(previous.pdfBytes,'base64');
  assert.equal(pdf.subarray(0,5).toString(),'%PDF-');
  if(process.argv[2])fs.writeFileSync(process.argv[2],pdf);
  console.log('PDF chat tests passed: missing input, supplied text, draft, previous answer, attachment and storage');
}
(async()=>{
  const PDFDocument=process.env.TEST_PDF_RUNTIME ?
    (await import(process.env.TEST_PDF_RUNTIME)).loadPdfDocumentConstructor() : require("pdfkit");
  await test(PDFDocument);
})().catch(e=>{console.error(e);process.exitCode=1});
